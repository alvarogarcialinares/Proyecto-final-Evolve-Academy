"""Resolución portable de rutas relativas del modelo, sin alterar manifiestos."""
from pathlib import Path, PurePosixPath, PureWindowsPath


def model_relative_path(value):
    """Acepta separadores Windows y POSIX; rechaza rutas absolutas y escapes."""
    if not isinstance(value, str) or not value:
        raise ValueError('Ruta de modelo vacía o inválida')
    windows = PureWindowsPath(value)
    normalized = PurePosixPath(value.replace(chr(92), '/'))
    if windows.drive or windows.root or normalized.is_absolute() or '..' in normalized.parts:
        raise ValueError('La ruta del modelo debe ser relativa al proyecto')
    if len(normalized.parts) < 2 or normalized.parts[0] != 'models':
        raise ValueError('El modelo debe estar dentro de models/')
    return Path(*normalized.parts)


def resolve_model_path(root, value):
    root = Path(root).resolve()
    model = (root / model_relative_path(value)).resolve()
    if not model.is_relative_to(root / 'models'):
        raise ValueError('Ruta de modelo fuera de models/')
    return model
