import asyncio
import typer
from benches.harness import run_bench

app = typer.Typer(add_completion=False)

@app.command()
def main(c: str = typer.Option(..., "-c", "--config", help="Path to bench_config.yaml")):
    asyncio.run(run_bench(c))

if __name__ == "__main__":
    app()
