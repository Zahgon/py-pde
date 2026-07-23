
from collections.abc import Sequence

from .misc import module_available


def register_modelrunner_hooks() -> None:
    """Register `modelrunner` hooks."""
    if not module_available("modelrunner"):
        return

    from modelrunner.storage import StorageBase, storage_actions
    from modelrunner.storage.utils import decode_class

    from ..fields.base import FieldBase
    from ..grids.base import GridBase

    def load_grid(storage: StorageBase, loc: Sequence[str]) -> GridBase:
        pass

    storage_actions.register("read_item", GridBase, load_grid)

    def save_grid(storage: StorageBase, loc: Sequence[str], grid: GridBase) -> None:
        pass

    storage_actions.register("write_item", GridBase, save_grid)

    def load_field(storage: StorageBase, loc: Sequence[str]) -> FieldBase:
        pass

    storage_actions.register("read_item", FieldBase, load_field)

    def save_field(storage: StorageBase, loc: Sequence[str], field: FieldBase) -> None:
        pass

    storage_actions.register("write_item", FieldBase, save_field)
