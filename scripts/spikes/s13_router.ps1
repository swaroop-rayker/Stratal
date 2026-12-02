# Spike S-13: what classifies a chat request (M13 K2; see s13_router.py).
#
# The embedding part runs on the CPU in the worker-cpu image. The LLM part runs Ollama with
# no network, as S-11 did, from the verified GGUF file, with a throwaway model store.
# Run with the stack's GPU users stopped (no inference, no GPU job): one GPU job at a time.

$ErrorActionPreference = "Stop"
$Image = "ollama/ollama:0.40.16@sha256:910d0d8107b538fb0894e63163eb195de0cc7aefcbc666dc62d3b18f71124592"
$Name = "s13-ollama"
$Store = "s13-ollama"
$Gguf = "/data/models/qwen3-1.7b-q4km/d7f544eead698dbd1f15126ef60b45a1e1933222/Qwen3-1.7B-Q4_K_M.gguf"
$Root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Mounts = @("-v", "${Root}\scripts:/app/scripts:ro", "-v", "${Root}\docs\spikes:/out",
    "-v", "${Root}\src\stratal\eval\router:/dev-set:ro")

docker run --rm --network none --memory 1900m -v stratal_stratal-data:/data:ro @Mounts `
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 stratal-worker-cpu `
    python scripts/spikes/s13_router.py --part embed
if ($LASTEXITCODE -ne 0) { throw "embed part failed" }

docker volume create $Store | Out-Null
try {
    docker run -d --name $Name --gpus all --network none --memory 4g -e OLLAMA_NO_CLOUD=1 `
        -e LLAMA_ARG_CACHE_RAM=0 -e OLLAMA_NUM_PARALLEL=1 `
        -v stratal_stratal-data:/data:ro -v "${Store}:/root/.ollama" $Image | Out-Null
    Start-Sleep -Seconds 3
    docker exec $Name sh -c "printf 'FROM %s\nPARAMETER num_ctx 4096\n' '$Gguf' > /tmp/Modelfile && ollama create s13-qwen -f /tmp/Modelfile"
    if ($LASTEXITCODE -ne 0) { throw "ollama create failed" }
    docker run --rm --network "container:$Name" @Mounts stratal-worker-cpu `
        python scripts/spikes/s13_router.py --part llm
    if ($LASTEXITCODE -ne 0) { throw "llm part failed" }
} finally {
    docker rm -f $Name | Out-Null
    docker volume rm $Store | Out-Null
}
