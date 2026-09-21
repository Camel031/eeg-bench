"""Tasks: what is being asked, how a fold runs, and how its units are scored."""
from eegbench.tasks import classification, verification
from eegbench.tasks.base import Task

__all__ = ["Task", "classification", "verification"]
