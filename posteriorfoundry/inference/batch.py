"""提供保留输入行序的流式似然查询。"""
from .likelihood import log_likelihood

def score_records(program, records):
    for index, record in enumerate(records):
        yield index, log_likelihood(program, record)

