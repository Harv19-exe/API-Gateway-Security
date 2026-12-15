"""Nạp Gensim khi thí nghiệm cũ thật sự cần; parser/metrics không kéo dependency train.
Không cung cấp model giả: nếu thiếu Gensim, train lịch sử vẫn dừng rõ ràng.
"""
from importlib.metadata import version,PackageNotFoundError


def gensim_version():
    """Ghi đúng môi trường vào receipt, không gán version của thư viện chưa cài."""
    try:return version('gensim')
    except PackageNotFoundError:return 'NOT_INSTALLED'


class FastText:
    """Factory trì hoãn import, luôn trả model Gensim thật hoặc báo thiếu dependency."""
    def __new__(cls,*args,**kwargs):
        """Giữ nguyên đối số protocol cũ, không đổi optimizer hay score âm thầm."""
        try:
            from gensim.models import FastText as GensimFastText
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError('Gensim required for historical experiment; product uses a separately evaluated CPU backend') from error
        return GensimFastText(*args,**kwargs)
