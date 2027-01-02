ms = input("modelscope ? (Y/n)")

if ms == "Y" or ms == "y":
    from loguru import logger
    from modelscope import snapshot_download

    cache_dir = input("model path (/mnt/data_cpfs/model_cache/modelscope/hub/Qwen): ").strip()
    if not cache_dir:
        cache_dir = "/mnt/data_cpfs/model_cache/modelscope/hub/Qwen"
    res = snapshot_download(input("model name: ").strip(), cache_dir=cache_dir)
    logger.success(res)

else:
    from huggingface_hub import snapshot_download

    repo_name = input("model name: ").strip()
    snapshot_download(repo_id=repo_name)
    print(f"Download {repo_name} succeeded")

# python -m scripts.download_model
# Qwen/Qwen3-0.6B
