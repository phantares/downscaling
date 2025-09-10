from enum import Enum

from .figure_logger import FigureLogger
from .class_figure_logger import ClassFigureLogger
from .edm_figure_logger import EdmFigureLogger


class FigureLoggerType(Enum):
    simple = FigureLogger
    classf = ClassFigureLogger
    edm = EdmFigureLogger
