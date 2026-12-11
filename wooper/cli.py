"""
Wooper Public CLI (Ollama-style command-line interface):
  wooper serve          — Launch the Wooper HTTP inference server (displays logo & update check)
  wooper run <model>    — Run a model (auto-converts to .woop on first use; chat, OCR, or image gen)
  wooper convert <src>  — Convert any model (Safetensors/HF/PyTorch/GGUF/ONNX) to .woop format
  wooper list           — List all converted .woop models in the local registry
  wooper ps             — Show live GPU VRAM, System RAM, and active model status
  wooper show <model>   — Inspect metadata & compression stats of a .woop model
  wooper rm <model>     — Remove a model from the registry
  wooper bench          — Benchmark Wooper OBT-4 / OBT-8 native CUDA Tensor Cores vs FP16/FP32
  wooper doctor         — Diagnose GPU, CUDA driver, native DLL, and dependencies
  wooper setup          — Automated setup: install missing packages & verify/compile native CUDA DLL
  wooper update         — Check for component/driver updates (exact old -> new) & upgrade
"""
import sys
import subprocess
from pathlib import Path
from typing import Optional
import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .branding import render_banner
from .enterprise import EnterpriseConfig
from .runtime.manager import WooperEngine
from .resources import InsufficientMemoryError
from .updater import check_updates, apply_updates, run_doctor

app = typer.Typer(
    name="wooper",
    help="Wooper — Universal High-Speed AI Inference Engine powered by Ortho-BitTensor (.woop).",
    add_completion=False,
)
console = Console()


def _version_callback(value: bool):
    if value:
        print(f"Wooper v{__version__}")
        raise typer.Exit()


@app.callback()
def _main_callback(
    version: bool = typer.Option(False, "--version", "-V", callback=_version_callback, is_eager=True, help="Show Wooper version and exit."),
):
    pass


def _print_update_notice(online: bool = True):
    try:
        rep = check_updates(online=online, timeout=1.5)
        ups = rep.get("updates_available", [])
        if ups:
            console.print("\n[bold yellow]Updates available:[/bold yellow]")
            for u in ups:
                console.print(f"  • [cyan]{u['component']}[/cyan]: {u['current']} → [bold green]{u['latest']}[/bold green]")
            console.print("  Run [bold]wooper update --apply[/bold] to upgrade.\n")
    except Exception:
        pass


@app.command()
def serve(
    model: Optional[str] = typer.Argument(None, help="Optional model name, path, or URL to pre-load on startup"),
    host: str = typer.Option("0.0.0.0", help="Bind host address"),
    port: int = typer.Option(11435, help="Bind HTTP port"),
    max_models: int = typer.Option(4, "--max-models", help="Maximum models resident in memory simultaneously"),
    max_concurrent: int = typer.Option(16, "--max-concurrent", help="Max concurrent inference requests"),
    rate_limit: int = typer.Option(0, "--rate-limit", help="Per-client requests/min (0 = unlimited)"),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Optional Bearer API key for enterprise auth"),
    config_file: Optional[str] = typer.Option(None, "--config", help="Path to enterprise JSON config file"),
    no_update_check: bool = typer.Option(False, help="Skip startup update check"),
):
    """Launch the Wooper Enterprise AI inference server (optionally pre-loading a model)."""
    import uvicorn
    from .server.app import create_app

    cfg = EnterpriseConfig.from_env_and_file(config_file)
    cfg.host = host
    cfg.port = port
    cfg.max_loaded_models = max_models
    cfg.max_concurrent_requests = max_concurrent
    if rate_limit > 0:
        cfg.rate_limit_rpm = rate_limit
    if api_key and api_key not in cfg.api_keys:
        cfg.api_keys.append(api_key)

    doc = run_doctor()
    extra = [
        f"\x1b[38;2;52;211;153mGPU:\x1b[0m     {doc['gpu']} ({doc['gpu_sm']}, Driver {doc['driver']})",
        f"\x1b[38;2;52;211;153mMemory:\x1b[0m  VRAM {doc['vram_gb']} | RAM {doc['ram_gb']}",
        f"\x1b[38;2;52;211;153mPool:\x1b[0m    Up to {cfg.max_loaded_models} concurrent models | {cfg.max_concurrent_requests} concurrent reqs",
        f"\x1b[38;2;251;191;36mListen:\x1b[0m  http://{host}:{port}  (OpenAI, SSE, /api/run, /metrics, /health/ready)",
    ]
    if model:
        extra.append(f"\x1b[38;2;96;165;250mModel:\x1b[0m   Pre-loading {model}...")
    print(render_banner(subtitle="Enterprise AI Inference Server", extra_lines=extra))
    if not no_update_check:
        _print_update_notice(online=True)

    uvicorn.run(create_app(config=cfg, startup_model=model), host=host, port=port, log_level="info")


@app.command()
def load(
    model: str = typer.Argument(..., help="Model name or path to pre-load into a running Wooper server"),
    server: str = typer.Option("http://127.0.0.1:11435", "--server", help="Wooper server URL"),
    pin: bool = typer.Option(False, "--pin", help="Pin model in memory (prevent LRU eviction)"),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Bearer API key if auth is enabled"),
):
    """Pre-load a model into memory on a running Wooper server (supports multiple loaded models)."""
    import httpx
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    r = httpx.post(f"{server}/api/load", json={"model": model, "pinned": pin}, headers=headers, timeout=180.0)
    r.raise_for_status()
    data = r.json()
    console.print(f"[bold green]Loaded '{data['name']}'[/bold green] (pinned={data.get('pinned')}) | {data.get('plan')}")


@app.command()
def unload(
    model: Optional[str] = typer.Argument(None, help="Model name to unload (omit or use --all to unload all)"),
    all_models: bool = typer.Option(False, "--all", help="Unload all resident models"),
    server: str = typer.Option("http://127.0.0.1:11435", "--server", help="Wooper server URL"),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="Bearer API key if auth is enabled"),
):
    """Unload one or all models from a running Wooper server."""
    import httpx
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    payload = {} if (all_models or not model) else {"model": model}
    r = httpx.post(f"{server}/api/unload", json=payload, headers=headers, timeout=30.0)
    r.raise_for_status()
    console.print(f"[green]{r.json()}[/green]")


@app.command()
def config(
    action: str = typer.Argument("show", help="'show' or 'init'"),
    path: str = typer.Option("wooper.json", "--path", help="Config file path"),
):
    """Inspect or generate an enterprise Wooper server configuration file."""
    if action == "init":
        cfg = EnterpriseConfig()
        cfg.save(path)
        console.print(f"[bold green]Created enterprise config template:[/bold green] {path}")
    else:
        cfg = EnterpriseConfig.from_env_and_file(path if Path(path).exists() else None)
        for k, v in cfg.__dict__.items():
            console.print(f"[cyan]{k:24s}[/cyan]: {v}")


@app.command()
def convert(
    source: str = typer.Argument(..., help="Path to Safetensors/HF dir, PyTorch, GGUF, or ONNX model"),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Model name in Wooper registry"),
    bits: str = typer.Option("4", "--bits", "-b", help="OBT precision: 4, 8, or adaptive"),
):
    """Convert any AI model into Wooper's high-speed `.woop` format."""
    print(render_banner(subtitle="Universal .woop Model Converter"))
    eng = WooperEngine()
    bits_val = bits if bits == "adaptive" else int(bits)
    console.print(f"[cyan]Converting[/cyan] {source} → .woop (OBT-{bits})...")
    res = eng.convert_and_register(source, name=name, bits=bits_val)
    console.print(
        f"[bold green]Done![/bold green] Registered [bold]{res['name']}[/bold] | "
        f"{res['orig_mb']:.1f} MB → {res['woop_mb']:.1f} MB ({res['compression']:.2f}×) | "
        f"OBT layers: {res['obt_tensors']} | Time: {res['elapsed_sec']:.2f}s"
    )


@app.command()
def run(
    model: str = typer.Argument(..., help="Registered model name, local path, or direct URL"),
    prompt: Optional[str] = typer.Option(None, "--prompt", "-p", help="Single-shot text prompt"),
    image: Optional[str] = typer.Option(None, "--image", "-i", help="Input image path or URL (for background removal, vision, VLM/OCR)"),
    output_image: Optional[str] = typer.Option(None, "--output", "-o", help="Output image path (default: Desktop/wooper_output.png)"),
    max_tokens: int = typer.Option(128, "--max-tokens", help="Max tokens to generate"),
    width: int = typer.Option(512, "--width", "-W", help="Image width (for image-gen)"),
    height: int = typer.Option(512, "--height", "-H", help="Image height (for image-gen)"),
    steps: int = typer.Option(4, "--steps", help="Diffusion steps (for image-gen)"),
):
    """Run any model (chat, prompt, background removal / ONNX vision, VLM OCR, or image generation)."""
    print(render_banner(subtitle=f"Running Model: {model}"))
    eng = WooperEngine()
    try:
        if prompt is not None or image is not None:
            res = eng.run(
                model_ref=model,
                prompt=prompt or "",
                image_path=image,
                output_image=output_image,
                max_new_tokens=max_tokens,
                width=width,
                height=height,
                steps=steps,
            )
            console.print(f"[dim]Placement: {res['plan']}[/dim]")
            if "output_image" in res:
                console.print(f"[bold green]Image saved to:[/bold green] {res['output_image']} ({res['elapsed_sec']}s)")
            else:
                console.print(f"\n{res['text']}\n")
                console.print(f"[dim]({res['tokens']} tokens in {res['elapsed_sec']:.2f}s — {res['tok_per_sec']:.1f} tok/s)[/dim]")
            return

        # Interactive REPL
        info = eng.load_model(model)
        console.print(f"[green]Loaded {info['name']}[/green] | {info['plan']}")
        console.print("[dim]Type your prompt (or '/bye' to exit):[/dim]")
        while True:
            user_in = input("\n>>> ").strip()
            if user_in.lower() in ("/bye", "exit", "quit"):
                break
            if not user_in:
                continue
            res = eng.run(model_ref=model, prompt=user_in, max_new_tokens=max_tokens)
            if "output_image" in res:
                console.print(f"[green]Saved image:[/green] {res['output_image']} ({res['elapsed_sec']}s)")
            else:
                print(res["text"])
                console.print(f"[dim]({res['tok_per_sec']:.1f} tok/s)[/dim]")
    except InsufficientMemoryError as e:
        console.print(f"[bold red]MEMORY LIMIT EXCEEDED:[/bold red] {e}")
        raise typer.Exit(code=2)


@app.command("list")
def list_models():
    """List all models in the Wooper registry."""
    eng = WooperEngine()
    models = eng.registry.list_models()
    table = Table(title="Wooper Local Model Registry (.woop)")
    table.add_column("Name", style="bold cyan")
    table.add_column("Format")
    table.add_column("Precision")
    table.add_column("Size (MB)", justify="right")
    table.add_column("Compression", justify="right")
    table.add_column("Updated")
    for m in models:
        table.add_row(
            m["name"],
            m.get("source_kind", "?"),
            f"OBT-{m.get('bits', '?')}",
            f"{m.get('woop_mb', 0):.1f}",
            f"{m.get('compression', 1):.2f}×",
            m.get("updated_at", ""),
        )
    console.print(table)


@app.command()
def ps():
    """Show GPU VRAM, System RAM, and active Wooper engine status."""
    eng = WooperEngine()
    st = eng.ps()
    for k, v in st.items():
        console.print(f"[cyan]{k:18s}[/cyan]: {v}")


@app.command()
def show(model: str = typer.Argument(..., help="Model name in registry")):
    """Show detailed metadata for a registered `.woop` model."""
    eng = WooperEngine()
    entry = eng.registry.get(model)
    if not entry:
        console.print(f"[red]Model '{model}' not found.[/red]")
        raise typer.Exit(code=1)
    for k, v in entry.items():
        console.print(f"[cyan]{k:16s}[/cyan]: {v}")


@app.command()
def rm(model: str = typer.Argument(..., help="Model name to remove")):
    """Remove a model from the Wooper registry."""
    eng = WooperEngine()
    if eng.registry.remove(model):
        console.print(f"[green]Removed '{model}'.[/green]")
    else:
        console.print(f"[red]Model '{model}' not found.[/red]")
        raise typer.Exit(code=1)


@app.command()
def bench(size: int = typer.Option(4096, help="Square matrix dimension M=N=K")):
    """Benchmark Wooper native CUDA OBT-4 / OBT-8 Tensor Cores vs PyTorch FP16 & FP32."""
    import time, torch
    import torch.nn as nn
    from .native.engine import OBTLinear

    print(render_banner(subtitle=f"GPU Matrix Benchmark ({size}×{size}×{size})"))
    dev = "cuda"
    flops = 2.0 * size * size * size
    x32 = torch.randn(size, size, device=dev, dtype=torch.float32) * 0.5
    lin32 = nn.Linear(size, size, bias=False, device=dev, dtype=torch.float32)
    x16 = x32.half()
    lin16 = nn.Linear(size, size, bias=False, device=dev, dtype=torch.float16)
    lin16.weight.data.copy_(lin32.weight.data.half())
    obt8 = OBTLinear.from_linear(lin16, bits=8)
    obt4 = OBTLinear.from_linear(lin16, bits=4)

    def _run(fn, iters=30):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1000.0

    with torch.no_grad():
        t32 = _run(lambda: lin32(x32), iters=10)
        t16 = _run(lambda: lin16(x16), iters=30)
        t8 = _run(lambda: obt8(x16), iters=30)
        t4 = _run(lambda: obt4(x16), iters=30)

    table = Table(title=f"Wooper Native CUDA Benchmark ({size}³ on {torch.cuda.get_device_name(0)})")
    table.add_column("Format", style="bold")
    table.add_column("Time (ms)", justify="right")
    table.add_column("Eff. TFLOPS", justify="right")
    table.add_column("vs FP32", justify="right")
    table.add_column("vs FP16", justify="right")
    for lbl, t in [("FP32 (cuBLAS)", t32), ("FP16 (cuBLAS TC)", t16), ("Wooper OBT-8 (E2E)", t8), ("Wooper OBT-4 (E2E)", t4)]:
        table.add_row(lbl, f"{t:.3f}", f"{flops/(t*1e-3)/1e12:.2f}", f"{t32/t:.2f}×", f"{t16/t:.2f}×")
    console.print(table)


@app.command()
def doctor():
    """Diagnose GPU, CUDA driver, native OBT DLL, memory, and dependencies."""
    print(render_banner(subtitle="System Diagnostics"))
    doc = run_doctor()
    for k, v in doc.items():
        console.print(f"[cyan]{k:18s}[/cyan]: {v}")


@app.command()
def setup():
    """Automated Wooper setup: install missing packages and verify/compile CUDA engine."""
    print(render_banner(subtitle="Automated Setup"))
    doc = run_doctor()
    if doc["missing_packages"]:
        from .updater import _pip_install_cmd
        console.print(f"[yellow]Installing missing packages:[/yellow] {', '.join(doc['missing_packages'])}")
        subprocess.check_call(_pip_install_cmd(*doc["missing_packages"]))
    if not doc["native_cuda_dll"]:
        build_script = Path(__file__).resolve().parent.parent / "scripts" / "build_native.ps1"
        console.print(f"[yellow]Compiling native CUDA engine via {build_script}...[/yellow]")
        subprocess.check_call(["powershell", "-ExecutionPolicy", "Bypass", "-File", str(build_script)])
    console.print("[bold green]Wooper setup complete! Run 'wooper doctor' or 'wooper serve'.[/bold green]")


@app.command()
def update(
    apply: bool = typer.Option(False, "--apply", help="Apply available upgrades now"),
):
    """Check for library & driver compatibility updates and optionally upgrade."""
    print(render_banner(subtitle="Update & Compatibility Manager"))
    rep = check_updates(online=True, timeout=3.0)
    console.print(f"Wooper: [bold]v{rep['wooper_version']}[/bold] | GPU: {rep['gpu_driver']['gpu']} | Driver: {rep['gpu_driver']['driver']} | CUDA: {rep['gpu_driver']['cuda_runtime']}")
    ups = rep["updates_available"]
    if not ups:
        console.print("[bold green]All tracked components are up to date![/bold green]")
        return
    table = Table(title="Available Component Updates")
    table.add_column("Component", style="cyan")
    table.add_column("Installed")
    table.add_column("Latest", style="bold green")
    for u in ups:
        table.add_row(u["component"], u["current"], u["latest"])
    console.print(table)
    if apply:
        console.print("[yellow]Applying updates...[/yellow]")
        res = apply_updates()
        for u in res["upgraded"]:
            console.print(f"  [green]✓ Upgraded {u['component']}: {u['current']} → {u['latest']}[/green]")
        for f in res["failed"]:
            console.print(f"  [red]✗ Failed {f['component']}: {f['error']}[/red]")
    else:
        console.print("Run [bold]wooper update --apply[/bold] to install these updates.")


def main():
    app()


if __name__ == "__main__":
    main()
