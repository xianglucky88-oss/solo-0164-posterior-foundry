"""配方共享权重的学习入口（模块路径别名）。

规范实现位于 :mod:`posteriorfoundry.recipes` 与
:mod:`posteriorfoundry.learning.shared`；本模块把配方模型、绑定校验、集中式
共享拟合与单轮发布集中在一个学习模块命名空间下，便于
``from posteriorfoundry.learning.recipe import Recipe, fit_shared`` 这样的导入。
"""
from ..recipes import (
    RecipeError, OptionBinding, RecipeBinding, Binding, PositionBinding,
    Recipe, SharedRecipe, RecipeGroup, RecipeSpec, SharedRecipeSpec,
    BoundPosition, SharingPlan, RecipePlan,
    coerce_recipe, coerce_recipes, bind_recipes, bind_recipe,
    recipes_from_definition,
    pool_recipe_counts, resolve_group_pseudocount,
    shared_weights_for_counts, apply_shared_weights, read_shared_weights,
)
from .shared import (
    SharedRound, SharedFitResult, collect_counts, batch_log_likelihood_sum,
    shared_round, fit_shared, shared_fit, fit_recipe, fit_recipes, run_shared_fit,
    resolve_smoothing,
)

__all__ = [
    'RecipeError', 'OptionBinding', 'RecipeBinding', 'Binding', 'PositionBinding',
    'Recipe', 'SharedRecipe', 'RecipeGroup', 'RecipeSpec', 'SharedRecipeSpec',
    'BoundPosition', 'SharingPlan', 'RecipePlan',
    'coerce_recipe', 'coerce_recipes', 'bind_recipes', 'bind_recipe',
    'recipes_from_definition',
    'pool_recipe_counts', 'resolve_group_pseudocount',
    'shared_weights_for_counts', 'apply_shared_weights', 'read_shared_weights',
    'SharedRound', 'SharedFitResult', 'collect_counts', 'batch_log_likelihood_sum',
    'shared_round', 'fit_shared', 'shared_fit', 'fit_recipe', 'fit_recipes',
    'run_shared_fit', 'resolve_smoothing', 'share_fit', 'fit_with_shared_weights',
]
