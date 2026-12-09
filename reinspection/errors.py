"""带定位信息的错误类型。

三类可预期错误分别对应初证据无解、读数定义冲突与方案错误；每个错误
都携带样品或方案节点定位，方便调用方直接定位问题来源。
"""


class InspectionError(Exception):
    """复检方案核算错误的基类，携带结构化定位信息。"""

    kind = 'inspection_error'

    def __init__(self, message, location=None):
        super().__init__(message)
        self.message = message
        self.location = dict(location) if location else {}

    def detail(self):
        return {'kind': self.kind, 'message': self.message, 'location': self.location}


class EvidenceError(InspectionError):
    """样品的初始证据没有任何相容赋值（零概率条件）。"""

    kind = 'evidence_impossible'


class ReadingError(InspectionError):
    """测试读数不能形成互斥且穷尽的划分。"""

    kind = 'reading_conflict'


class SchemeError(InspectionError):
    """方案 DAG 的结构或运行时分支不合法。"""

    kind = 'scheme_error'


class SpecificationError(InspectionError):
    """输入声明本身不合法（未知引用、坏费用、坏代价表等）。"""

    kind = 'specification_error'
