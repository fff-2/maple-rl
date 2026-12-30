"""학습의 바탕: 환경 연결, 신경망, 좌우 뒤집기."""

import sys

from core import memory, networks

# 폴더로 나누기 전에 저장한 모델은 이 이름으로 클래스를 찾는다
sys.modules.setdefault("memory", memory)
sys.modules.setdefault("networks", networks)
