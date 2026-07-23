
from pde.tools.config import Parameter

DEFAULT_CONFIG: dict[str, Parameter] = {
    "device": Parameter(
        value="cpu",
        cls=str,
        description="Determines the device that is used for the torch backend. Common "
        "options include `cpu`, `cuda`, and more specific choices, like `cuda:0`. The "
        "special value `auto` chooses `cuda` if available, otherwise `cpu`.",
    ),
    "dtype_downcasting": Parameter(
        value=True,
        cls=bool,
        description="Determines whether dtype downcasting is used automatically. A "
        "typical example are torch devices that only support float32, so the numpy "
        "arrays using float64 need to be converted. If enabled, this happens "
        "automatically.",
    ),
    "compile": Parameter(
        value=True,
        cls=bool,
        description="Enables compilation in the `torch` backend.",
    ),
}
