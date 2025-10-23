"""Example: programmatically run the harness using the mock provider and print the summary path."""
import asyncio, sys
sys.path.insert(0, '')
from benches.harness import run_bench


async def main():
    await run_bench('bench_config.yaml')


if __name__ == '__main__':
    asyncio.run(main())
    print('Wrote reports to reports/demo_mock.*')
