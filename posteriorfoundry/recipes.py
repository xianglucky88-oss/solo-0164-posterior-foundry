"""按选项身份在电路的多个混合位置之间共享配方权重。

一个 :class:`Recipe` 描述一份“配方”：

* ``options`` 是该配方的选项身份词表（稳定的规范顺序，仅用于报告与计数对齐，
  不代表任何电路槽位顺序）；
* ``bindings`` 把电路中的若干混合节点（“位置”）绑定到这份配方。每个绑定给出
  与该 ``Mixture.children`` 槽位逐一对齐的选项身份序列——同名选项在不同位置可以
  接到完全不同的子电路，绑定只负责把槽位解释成选项身份。

训练时各绑定位置的分支期望计数按选项身份汇总，每组只使用一份平滑设置做一次
归一化，然后把同一份共享权重按各位置自己的槽位顺序映射回发布电路。选项换序
只是绑定序列的排列，含义不变；缺项、重复选项或重复绑定都会抛出
:class:`RecipeError`（``ValueError`` 子类）。
"""
from dataclasses import dataclass, replace
from math import isfinite

from .compile import compile_circuit
from .definition import Definition
from .node import Leaf, Mixture
from .probability import normalize
from .instructions import MixtureOp

__all__ = [
    'RecipeError', 'OptionBinding', 'RecipeBinding', 'Binding',
    'Recipe', 'SharedRecipe', 'RecipeGroup',
    'BoundPosition', 'SharingPlan', 'RecipePlan',
    'coerce_recipe', 'coerce_recipes', 'bind_recipes', 'bind_recipe',
    'recipes_from_definition',
    'pool_recipe_counts', 'resolve_group_pseudocount',
    'shared_weights_for_counts', 'apply_shared_weights',
    'read_shared_weights',
]


class RecipeError(ValueError):
    """配方绑定或共享权重配置非法。"""


def _nonempty_string(value, what):
    if not isinstance(value, str) or not value:
        raise RecipeError(f'{what} must be a nonempty string, got {value!r}')
    return value


def _first_present(mapping, keys, default):
    for key in keys:
        if key in mapping:
            return mapping[key]
    return default


def _clean_options(options, what):
    if options is None:
        return None
    try:
        result = tuple(options)
    except TypeError as exc:
        raise RecipeError(f'{what} must be a sequence of option names') from exc
    if not result:
        raise RecipeError(f'{what} must contain at least one option')
    cleaned = []
    seen = set()
    for option in result:
        name = _nonempty_string(option, f'{what} option')
        if name in seen:
            raise RecipeError(f'duplicate option {name!r} in {what}')
        seen.add(name)
        cleaned.append(name)
    return tuple(cleaned)


def _clean_pseudocount(value, what):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RecipeError(f'{what} pseudocount must be a finite nonnegative number')
    value = float(value)
    if not isfinite(value) or value < 0:
        raise RecipeError(f'{what} pseudocount must be finite and nonnegative, got {value}')
    return value


@dataclass(frozen=True)
class OptionBinding:
    """一个混合位置到配方选项身份的绑定。

    ``options[j]`` 是该位置 ``Mixture.children[j]`` 槽位所对应的选项身份。
    """

    position: str
    options: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, 'position', _nonempty_string(self.position, 'binding position'))
        cleaned = _clean_options(self.options, f'binding for position {self.position!r}')
        if cleaned is None:
            raise RecipeError(f'binding for position {self.position!r} needs options')
        object.__setattr__(self, 'options', cleaned)


# 语义别名：不同调用习惯下的同一概念。
RecipeBinding = OptionBinding
Binding = OptionBinding
PositionBinding = OptionBinding


def _coerce_binding(entry):
    if isinstance(entry, OptionBinding):
        return entry
    if isinstance(entry, dict):
        position = entry.get('position', entry.get('node', entry.get('key', entry.get('name'))))
        options = entry.get('options', entry.get('option_names', entry.get('labels', entry.get('names'))))
        if position is None or options is None:
            raise RecipeError(f'cannot interpret binding mapping: {entry!r}')
        return OptionBinding(position, options)
    if isinstance(entry, (tuple, list)) and len(entry) == 2:
        return OptionBinding(entry[0], entry[1])
    raise RecipeError(f'cannot interpret recipe binding: {entry!r}')


def _coerce_bindings(bindings):
    if bindings is None:
        return ()
    if isinstance(bindings, dict):
        # 紧凑形式：{位置名: 该位置槽位对应的选项身份序列}
        return tuple(OptionBinding(position, options) for position, options in bindings.items())
    try:
        entries = tuple(bindings)
    except TypeError as exc:
        raise RecipeError('recipe bindings must be a mapping or a sequence of bindings') from exc
    result = []
    for entry in entries:
        if isinstance(entry, OptionBinding):
            result.append(entry)
        elif isinstance(entry, dict) and 'options' not in entry and any(
                key in entry for key in ('position', 'node', 'key')):
            result.append(_coerce_binding(entry))
        elif isinstance(entry, dict):
            # 也允许 {position: options} 的单条映射混在序列里。
            if len(entry) == 1:
                (position, options), = entry.items()
                result.append(OptionBinding(position, options))
            else:
                result.append(_coerce_binding(entry))
        elif isinstance(entry, (tuple, list)) and len(entry) == 2 and isinstance(entry[0], str):
            result.append(OptionBinding(entry[0], entry[1]))
        else:
            result.append(_coerce_binding(entry))
    return tuple(result)


class Recipe:
    """一份配方的身份词表与全部绑定位置。

    构造方式（任选其一）::

        Recipe('drink', ('vanilla', 'caramel'),
               [OptionBinding('mix_a', ('vanilla', 'caramel')),
                OptionBinding('mix_b', ('caramel', 'vanilla'))],
               pseudocount=0.1)

        Recipe('drink', ('vanilla', 'caramel'),
               {'mix_a': ('vanilla', 'caramel'),
                'mix_b': ('caramel', 'vanilla')},
               pseudocount=0.1)

        Recipe({'name': 'drink', 'options': ('vanilla', 'caramel'),
                'bindings': {'mix_a': ('vanilla', 'caramel')},
                'pseudocount': 0.1})

    ``pseudocount=None`` 表示沿用训练调用给出的全局平滑设置；每份配方至多持有
    一份平滑设置。
    """

    def __init__(self, name=None, options=None, bindings=None, pseudocount=None, *,
                 group=None, option_names=None, positions=None, sites=None,
                 binding_map=None, smoothing=None, prior=None, spec=None):
        if isinstance(name, dict):
            if any(v is not None for v in (options, bindings, pseudocount, group,
                                           option_names, positions, sites,
                                           binding_map, smoothing, prior, spec)):
                raise RecipeError('Recipe(spec_mapping) cannot be combined with other arguments')
            spec = name
            name = None
        if spec is not None:
            if not isinstance(spec, dict):
                raise RecipeError('recipe spec must be a mapping')
            name = _first_present(spec, ('name', 'recipe', 'group'), name)
            options = _first_present(spec, ('options', 'option_names', 'labels'), options)
            bindings = _first_present(
                spec, ('bindings', 'positions', 'sites', 'links', 'binding_map'), bindings)
            pseudocount = _first_present(
                spec, ('pseudocount', 'smoothing', 'prior'), pseudocount)

        name = name if name is not None else group
        options = options if options is not None else option_names
        bindings = bindings if bindings is not None else (
            positions if positions is not None else
            (sites if sites is not None else binding_map))
        pseudocount = pseudocount if pseudocount is not None else (
            smoothing if smoothing is not None else prior)

        self.name = _nonempty_string(name, 'recipe name') if name is not None else None
        if self.name is None:
            raise RecipeError('recipe requires a nonempty name')
        self.options = _clean_options(options, f'recipe {self.name!r} options')
        self.bindings = _coerce_bindings(bindings)
        if not self.bindings:
            raise RecipeError(f'recipe {self.name!r} requires at least one binding position')
        self.pseudocount = _clean_pseudocount(pseudocount, f'recipe {self.name!r}')
        if self.options is not None:
            declared = set(self.options)
            for binding in self.bindings:
                bound = set(binding.options)
                missing = [o for o in self.options if o not in bound]
                unknown = sorted(bound - declared)
                if missing or unknown:
                    details = []
                    if missing:
                        details.append('missing option(s) ' + ', '.join(map(repr, missing)))
                    if unknown:
                        details.append('unknown option(s) ' + ', '.join(map(repr, unknown)))
                    raise RecipeError(
                        f'recipe {self.name!r} position {binding.position!r}: '
                        + '; '.join(details))
        else:
            # 未显式给出规范词表时，以第一个绑定的顺序作为规范顺序，
            # 但仍要求所有绑定覆盖同一组身份。
            self.options = self.bindings[0].options
            first = set(self.options)
            for binding in self.bindings[1:]:
                if set(binding.options) != first:
                    raise RecipeError(
                        f'recipe {self.name!r} position {binding.position!r} '
                        f'options {binding.options!r} do not match canonical '
                        f'options {self.options!r}')
        # 同一配方内同一位置不得重复绑定。
        seen_positions = set()
        for binding in self.bindings:
            if binding.position in seen_positions:
                raise RecipeError(
                    f'position {binding.position!r} is bound more than once '
                    f'in recipe {self.name!r}')
            seen_positions.add(binding.position)

    @property
    def binding_map(self):
        """返回 ``{位置名: 槽位选项序列}`` 的紧凑视图。"""
        return {binding.position: binding.options for binding in self.bindings}

    def with_pseudocount(self, pseudocount):
        """返回同身份、同绑定但平滑设置不同的新配方（每组仅一份平滑）。"""
        return Recipe(self.name, self.options, self.bindings, pseudocount=pseudocount)

    def canonical_index(self):
        return {option: index for index, option in enumerate(self.options)}

    def __repr__(self):
        return (f'Recipe(name={self.name!r}, options={self.options!r}, '
                f'bindings={self.bindings!r}, pseudocount={self.pseudocount!r})')

    def __eq__(self, other):
        if not isinstance(other, Recipe):
            return NotImplemented
        return (self.name == other.name and self.options == other.options
                and self.bindings == other.bindings and self.pseudocount == other.pseudocount)

    def __hash__(self):
        return hash((self.name, self.options, self.bindings, self.pseudocount))


# 参考命名别名。
SharedRecipe = Recipe
RecipeGroup = Recipe
RecipeSpec = Recipe
SharedRecipeSpec = Recipe


def _is_option_sequence(value):
    return (isinstance(value, (tuple, list)) and len(value) > 0
            and all(isinstance(item, str) and item for item in value))


def coerce_recipe(spec):
    """把单个配方配置（:class:`Recipe`、映射或紧凑结构）规范化为 :class:`Recipe`。"""
    if isinstance(spec, Recipe):
        return spec
    if isinstance(spec, dict):
        # 扁平的 {位置名: 选项身份序列}：视为一个匿名配方组。
        if spec and all(isinstance(key, str) and _is_option_sequence(value)
                        for key, value in spec.items()):
            return Recipe('recipe', None, dict(spec))
        # {name: {position: options, ...}} 的分组映射形式。
        if 'name' not in spec and ('bindings' in spec or 'positions' in spec or 'sites' in spec):
            return Recipe(spec)
        if len(spec) == 1 and all(isinstance(key, str) and isinstance(value, dict)
                                  for key, value in spec.items()):
            name, body = next(iter(spec.items()))
            if isinstance(body, Recipe):
                return body
            if isinstance(body, dict):
                return Recipe(name, body.get('options'),
                              body.get('bindings', body.get('positions', body)),
                              body.get('pseudocount'))
        return Recipe(spec)
    if isinstance(spec, (tuple, list)):
        # (name, options, {position: options}) 或 (name, {position: options})
        if len(spec) == 2 and isinstance(spec[1], dict):
            return Recipe(spec[0], None, spec[1])
        if len(spec) == 3:
            return Recipe(spec[0], spec[1], spec[2])
    raise RecipeError(f'cannot interpret recipe specification: {spec!r}')


def coerce_recipes(recipes):
    """把多种配方集合写法规范化为元组。

    接受 :class:`Recipe` 序列、``{配方名: {位置: 选项}}`` 的分组映射，或单个
    扁平的 ``{位置: 选项序列}`` 映射（归入名为 ``'recipe'`` 的组）。
    """
    if recipes is None:
        return ()
    if isinstance(recipes, Recipe):
        return (recipes,)
    if isinstance(recipes, dict):
        # 扁平位置映射：{position: (option, ...)} -> 单个配方组。
        if recipes and all(isinstance(key, str) and _is_option_sequence(value)
                            for key, value in recipes.items()):
            return (Recipe('recipe', None, dict(recipes)),)
        # 区分 {recipe_name: Recipe/spec} 与单个 Recipe 的 spec 映射。
        if all(isinstance(value, (Recipe, dict, tuple, list)) and not isinstance(value, OptionBinding)
               for value in recipes.values()) and recipes:
            result = []
            for name, body in recipes.items():
                if isinstance(body, Recipe):
                    result.append(body)
                elif isinstance(body, dict) and any(k in body for k in ('options', 'bindings',
                                                                         'positions', 'sites',
                                                                         'pseudocount')):
                    result.append(coerce_recipe({'name': name, **body}))
                elif isinstance(body, dict):
                    # {position: options}
                    result.append(Recipe(name, None, body))
                else:
                    recipe = coerce_recipe(body)
                    if recipe.name != name:
                        raise RecipeError(
                            f'recipe mapping key {name!r} disagrees with recipe name {recipe.name!r}')
                    result.append(recipe)
            return tuple(result)
        return (coerce_recipe(recipes),)
    try:
        return tuple(coerce_recipe(item) for item in recipes)
    except TypeError as exc:
        raise RecipeError('recipes must be a Recipe, a mapping, or a sequence of recipes') from exc


@dataclass(frozen=True)
class BoundPosition:
    """编译期解析后的一个绑定位置。"""

    recipe: str
    node: str
    index: int
    slot_options: tuple[str, ...]


@dataclass(frozen=True)
class SharingPlan:
    """针对某个已编译程序解析并校验后的全部配方绑定。"""

    recipes: tuple[Recipe, ...]
    positions: tuple[BoundPosition, ...]
    by_index: dict[int, BoundPosition]
    recipe_by_name: dict[str, Recipe]

    def recipe(self, name):
        return self.recipe_by_name[name]

    def option_index_for(self, recipe_name):
        return {option: i for i, option in enumerate(self.recipe_by_name[recipe_name].options)}

    def is_bound(self, index):
        return index in self.by_index

    def grouped_positions(self):
        result = {recipe.name: [] for recipe in self.recipes}
        for position in self.positions:
            result[position.recipe].append(position)
        return result


RecipePlan = SharingPlan
RecipeSharingPlan = SharingPlan
SharingRegistry = SharingPlan


def bind_recipes(program, recipes):
    """校验配方配置与已编译电路的一致性，返回 :class:`SharingPlan`。

    检查内容：位置存在且为混合节点；绑定选项数与该混合子节点数一致；所有配方
    的位置互不重叠；每个配方的选项身份集合在各位置完整且无重复。
    """
    recipe_tuple = coerce_recipes(recipes)
    positions = []
    by_index = {}
    recipe_by_name = {}
    occupied = {}
    for recipe in recipe_tuple:
        if recipe.name in recipe_by_name:
            raise RecipeError(f'duplicate recipe name: {recipe.name!r}')
        recipe_by_name[recipe.name] = recipe
        for binding in recipe.bindings:
            key = binding.position
            if key not in program.order:
                raise RecipeError(
                    f'recipe {recipe.name!r} binds unknown circuit position {key!r}; '
                    f'known nodes: {", ".join(program.order)}')
            index = program.order.index(key)
            op = program.operations[index]
            node = program.definition.nodes[key]
            if not isinstance(op, MixtureOp) or not isinstance(node, Mixture):
                raise RecipeError(
                    f'recipe {recipe.name!r} can only bind mixture positions; '
                    f'{key!r} is {type(node).__name__}')
            child_count = len(op.children)
            if len(binding.options) != child_count:
                raise RecipeError(
                    f'recipe {recipe.name!r} position {key!r} has {child_count} children '
                    f'but binding lists {len(binding.options)} options '
                    f'{binding.options!r}')
            if key in occupied:
                raise RecipeError(
                    f'position {key!r} is bound by both recipe '
                    f'{occupied[key]!r} and recipe {recipe.name!r}; '
                    'each position can belong to only one recipe group')
            occupied[key] = recipe.name
            bound = BoundPosition(recipe.name, key, index, binding.options)
            positions.append(bound)
            by_index[index] = bound
    return SharingPlan(tuple(recipe_tuple), tuple(positions), dict(by_index), dict(recipe_by_name))


def bind_recipe(program, recipe):
    """绑定单个配方，返回只含该配方的 :class:`SharingPlan`。"""
    return bind_recipes(program, (coerce_recipe(recipe),))


def recipes_from_definition(definition_or_program, pseudocount=None):
    """从混合节点上的 ``recipe``/``options`` 标注派生配方集合。

    这是除显式 :class:`Recipe` 绑定之外的第二种声明方式：电路定义中同名
    ``recipe`` 的多个 :class:`Mixture` 位置自动归为一组，每个节点的
    ``options`` 与其子槽位对齐。派生结果仍经过完整的缺项/重复/长度校验。
    """
    definition = getattr(definition_or_program, 'definition', definition_or_program)
    grouped = {}
    order = []
    for key, node in definition.nodes.items():
        if not isinstance(node, Mixture) or not getattr(node, 'recipe', None):
            continue
        group_name = node.recipe
        if node.options is None:
            raise RecipeError(
                f'mixture position {key!r} declares recipe {group_name!r} '
                'but has no option identities (Mixture.options)')
        if group_name not in grouped:
            grouped[group_name] = []
            order.append(group_name)
        grouped[group_name].append(OptionBinding(key, node.options))
    return tuple(Recipe(name, None, tuple(grouped[name]), pseudocount=pseudocount)
                 for name in order)


def pool_recipe_counts(totals, plan):
    """把各绑定位置的逐槽期望计数按选项身份汇总为每组的规范计数向量。

    ``totals`` 与 :func:`posteriorfoundry.learning.counts.empty_counts` 的结构
    相同：``{指令索引: 逐槽计数列表}``。
    """
    pooled = {recipe.name: [0.0] * len(recipe.options) for recipe in plan.recipes}
    for bound in plan.positions:
        vector = totals.get(bound.index)
        if vector is None:
            raise RecipeError(f'missing count vector for bound position {bound.node!r}')
        if len(vector) != len(bound.slot_options):
            raise RecipeError(
                f'count vector length for position {bound.node!r} does not match binding')
        accumulator = pooled[bound.recipe]
        index_map = plan.option_index_for(bound.recipe)
        for slot, option in enumerate(bound.slot_options):
            accumulator[index_map[option]] += vector[slot]
    return pooled


def resolve_group_pseudocount(recipe, trainer_pseudocount):
    """每组只解析出一份平滑设置：配方显式值优先，否则沿用训练全局值。"""
    if recipe.pseudocount is not None:
        return recipe.pseudocount
    return trainer_pseudocount


def shared_weights_for_counts(plan, pooled, trainer_pseudocount=0.0):
    """由汇总计数计算每组按规范选项顺序的共享权重。

    完全沿用 :func:`posteriorfoundry.probability.normalize` 的伪计数语义：
    每个选项 ``count + pseudocount`` 后归一化。仅当平滑为 0 且整组计数全为 0
    （理论上的零质量退化）时回退为均匀分布，保证发布权重始终合法。
    """
    weights = {}
    for recipe in plan.recipes:
        counts = pooled[recipe.name]
        pc = resolve_group_pseudocount(recipe, trainer_pseudocount)
        uniform = (1.0 / len(recipe.options),) * len(recipe.options)
        weights[recipe.name] = normalize(counts, uniform, pc)
    return weights


def mapped_position_weights(plan, shared_weights, bound):
    """把规范共享权重映射回某个绑定位置自己的槽位顺序。"""
    canonical = shared_weights[bound.recipe]
    index_map = plan.option_index_for(bound.recipe)
    return tuple(canonical[index_map[option]] for option in bound.slot_options)


def apply_shared_weights(program, plan, totals, shared_weights, trainer_pseudocount=0.0):
    """发布新一轮电路。

    * 绑定的混合位置：用该轮同一份共享权重按各自槽位映射后替换权重，子节点
      （即原有子电路）原样保留；
    * 未绑定的混合节点与所有分类叶：沿用既有逐节点计数 + 全局伪计数重估；
    * 返回新的只读 :class:`~posteriorfoundry.program.Program`。
    """
    snapshot = program.definition
    nodes = dict(snapshot.nodes)
    for index, row in totals.items():
        key = program.order[index]
        old = nodes[key]
        if isinstance(old, Leaf):
            nodes[key] = Leaf(old.variable, normalize(row, old.probabilities, trainer_pseudocount))
        elif isinstance(old, Mixture):
            bound = plan.by_index.get(index)
            if bound is not None:
                mapped = mapped_position_weights(plan, shared_weights, bound)
                # replace 保留 recipe/options 等标注与节点身份语义，只换权重。
                nodes[key] = replace(old, weights=mapped)
            else:
                nodes[key] = replace(old, weights=normalize(
                    row, old.weights, trainer_pseudocount))
        else:
            # Product 没有参数；计数表中不会出现，但保持节点原样。
            continue
    return compile_circuit(Definition(snapshot.variables, nodes, snapshot.root))


def read_shared_weights(program, plan):
    """从已发布电路读回每组按选项身份解释的共享权重。

    返回 ``{配方名: {选项身份: 权重}}``；同一组在所有绑定位置读到的同名选项
    权重必然相同（由发布流程保证），可用于发布一致性校验。
    """
    result = {recipe.name: {} for recipe in plan.recipes}
    for bound in plan.positions:
        node = program.definition.nodes[bound.node]
        if not isinstance(node, Mixture):
            raise RecipeError(f'position {bound.node!r} is not a mixture in published circuit')
        if len(node.weights) != len(bound.slot_options):
            raise RecipeError(f'published weight length mismatch at {bound.node!r}')
        for option, weight in zip(bound.slot_options, node.weights):
            prior = result[bound.recipe].get(option)
            if prior is not None and abs(prior - weight) > 0.0:
                # 完全一致的发布值不应有任何差异；保留严格检查以便发现接线错误。
                raise RecipeError(
                    f'inconsistent shared weight for option {option!r} in recipe '
                    f'{bound.recipe!r}: {prior!r} vs {weight!r}')
            result[bound.recipe][option] = weight
    return result
