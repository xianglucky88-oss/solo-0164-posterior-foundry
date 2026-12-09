"""集中暴露面向调用者的定义及查询入口。"""
from .domain import Variable
from .node import Leaf, Product, Mixture
from .definition import Definition
from .compile import compile_circuit
from .inference.likelihood import log_likelihood, mean_log_likelihood
from .inference.posterior import marginals
from .learning.fit import fit
from .recipes import (
    RecipeError, OptionBinding, RecipeBinding, Binding,
    Recipe, SharedRecipe, RecipeGroup, RecipeSpec, SharedRecipeSpec,
    BoundPosition, SharingPlan, RecipePlan, RecipeSharingPlan,
    bind_recipes, bind_recipe, coerce_recipes, recipes_from_definition,
    pool_recipe_counts, shared_weights_for_counts,
    apply_shared_weights, read_shared_weights,
)
from .learning.shared import (
    SharedRound, SharedFitResult, fit_shared, shared_fit, fit_recipe, fit_recipes,
    share_fit, fit_with_shared_weights, train_shared, shared_training,
    shared_round, collect_counts, resolve_smoothing,
)
from .learning.stations import (
    StationReport, StationStats, WorkerReport, Station, Worker, Site,
    fit_stations, federated_fit, fit_workers, distributed_fit, train_stations,
    merge_reports, merge_counts, aggregate_reports, coerce_stations,
)

__all__ = [
    # 既有公开入口
    'Variable', 'Leaf', 'Product', 'Mixture', 'Definition', 'compile_circuit',
    'log_likelihood', 'mean_log_likelihood', 'marginals', 'fit',
    # 配方身份共享
    'RecipeError', 'OptionBinding', 'RecipeBinding', 'Binding',
    'Recipe', 'SharedRecipe', 'RecipeGroup', 'RecipeSpec', 'SharedRecipeSpec',
    'BoundPosition', 'SharingPlan', 'RecipePlan', 'RecipeSharingPlan',
    'bind_recipes', 'bind_recipe', 'coerce_recipes', 'recipes_from_definition',
    'pool_recipe_counts', 'shared_weights_for_counts',
    'apply_shared_weights', 'read_shared_weights',
    'SharedRound', 'SharedFitResult', 'fit_shared', 'shared_fit',
    'fit_recipe', 'fit_recipes', 'share_fit', 'fit_with_shared_weights',
    'train_shared', 'shared_training',
    'shared_round', 'collect_counts', 'resolve_smoothing',
    # 站点 / 工作端聚合
    'StationReport', 'StationStats', 'WorkerReport', 'Station', 'Worker', 'Site',
    'fit_stations', 'federated_fit', 'fit_workers', 'distributed_fit',
    'train_stations',
    'merge_reports', 'merge_counts', 'aggregate_reports', 'coerce_stations',
]
