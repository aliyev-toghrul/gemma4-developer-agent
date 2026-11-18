# vLLM server (team comments saxlanilib, starter-in adapter yoxlamasi elave olunub)
if DO_EVAL:
    import torch, litellm
    from adk_submission import VllmConfig, VllmServer, discover_adapters
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
    from swegemma.models import load_tasks

    litellm.drop_params = True  # lazim olmayan parameterleri avtomatik at

    MODEL_PATH = Path(f'/kaggle/input/models/google/gemma-4/other/{MODEL_NAME}/2')
    assert MODEL_PATH.exists(), f'Model tapılmadı: {MODEL_PATH}'

    adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    adapter_map = getattr(adapters, 'adapters', None) or {}
    ranks = [r for a in adapter_map.values() if (r := getattr(a, 'rank', None))]
    extra = (('--hf-overrides', '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}')
             if MODEL_NAME == 'gemma-4-12b-it-qat-w4a16-ct' else ())
    gpus = torch.cuda.device_count()
    tp = 4 if gpus >= 4 else (2 if gpus >= 2 else 1)

    server = VllmServer(VllmConfig(
        model=str(MODEL_PATH), port=8000, host='127.0.0.1',
        tool_call_parser='gemma4', reasoning_parser='gemma4',
        max_model_len=32768,            # scorer ile eyni
        dtype='bfloat16',
        gpu_memory_utilization=0.90,    # scorer ile eyni
        enable_auto_tool_choice=True,
        enable_lora=bool(adapter_map), max_loras=max(1, len(adapter_map)),
        max_lora_rank=max(ranks) if ranks else 128,
        scheduler_reserve_full_isl=False,
        tensor_parallel_size=tp,
        startup_timeout=1200,
        extra_args=extra,
    ), adapter_manifest=adapters)
    t = time.time()
    server.start()
    SERVER_STARTUP_MIN = (time.time() - t) / 60
    models = server.create_model_registry(aliases=[MODEL_NAME], model_prefix='openai/', api_key='EMPTY')
    print(f'Server hazırdır: {server.base_url} (tp={tp}, gpus={gpus}, startup {SERVER_STARTUP_MIN:.1f} min)')
