# experiments/run.py — 실험 실행 엔트리포인트
# 사용법: python experiments/run.py --exp E1a
import argparse


EXPERIMENTS = [
    "E1a", "E1b", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="파노라마 실험 실행")
    parser.add_argument("--exp", choices=EXPERIMENTS, required=True, help="실험 ID")
    args = parser.parse_args()

    raise NotImplementedError(f"실험 {args.exp} 미구현")


if __name__ == "__main__":
    main()
