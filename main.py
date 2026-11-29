
import argparse
import sys

from src.llm.groq_provider import GroqProvider

from src.factory.pipeline import run_factory


def main() -> int:

    parser = argparse.ArgumentParser(
        prog="ForgeAI",

        description=(
            "Autonomous grounded AI agent factory"
        )
    )

    parser.add_argument(
        "--brief",

        required=True,

        help="Description of the desired agent."
    )

    parser.add_argument(
        "--docs",

        required=True,

        help="Path to the document directory."
    )

    parser.add_argument(
        "--unattended",

        action="store_true",

        help=(
            "Generate requirements without "
            "interactive clarification."
        )
    )

    parser.add_argument(
        "--max-iterations",

        type=int,

        choices=range(0, 4),

        default=3,

        help="Maximum optimization iterations."
    )

    parser.add_argument(
        "--target-pass-rate",

        type=float,

        default=1.0,

        help="Desired pass rate between 0 and 1."
    )

    parser.add_argument(
        "--debug",

        action="store_true",

        help="Display full error traceback."
    )

    args = parser.parse_args()

    if not 0.0 <= args.target_pass_rate <= 1.0:

        parser.error(
            "--target-pass-rate must be "
            "between 0 and 1."
        )

    print("\n" + "=" * 60)

    print("FORGEAI")

    print("Autonomous Grounded Agent Factory")

    print("=" * 60)

    try:

        llm = GroqProvider()

        run_factory(
            llm=llm,

            brief=args.brief,

            document_dir=args.docs,

            unattended=args.unattended,

            max_iterations=args.max_iterations,

            target_pass_rate=args.target_pass_rate
        )

        return 0

    except KeyboardInterrupt:

        print("\nPipeline interrupted by user.")

        return 130

    except Exception as exc:

        if args.debug:

            raise

        print(
            f"\nPipeline failed: "
            f"{type(exc).__name__}: {exc}",

            file=sys.stderr
        )

        return 1


if __name__ == "__main__":

    sys.exit(main())
