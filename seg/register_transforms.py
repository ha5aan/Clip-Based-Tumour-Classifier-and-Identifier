# seg/register_transforms.py
import importlib
from mmengine.registry import TRANSFORMS

def safe_import_transform(module_paths, class_names):
    """Try multiple possible import paths until one works."""
    for module_path in module_paths:
        try:
            mod = importlib.import_module(module_path)
            found = {}
            for cls_name in class_names:
                if hasattr(mod, cls_name):
                    found[cls_name] = getattr(mod, cls_name)
            if found:
                return found
        except ImportError:
            continue
    raise ImportError(f"❌ None of these paths contained {class_names}: {module_paths}")

# All known MMSeg transform locations
transform_sources = [
    "mmseg.datasets.transforms",            # v1.3+
    "mmseg.datasets.transforms.loading",    # v1.2
    "mmseg.datasets.pipelines",             # legacy (<1.0)
]

needed_classes = [
    "LoadImageFromFile",
    "LoadAnnotations",
    "Resize",
    "RandomFlip",
    "PackSegInputs"
]

found_transforms = safe_import_transform(transform_sources, needed_classes)

for name, cls in found_transforms.items():
    TRANSFORMS.register_module(module=cls, name=name, force=True)

print("✅ Registered dataset transforms:", list(found_transforms.keys()))
