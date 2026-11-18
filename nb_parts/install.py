import os, glob, shutil, subprocess, sys, importlib, logging, json, re, time
from pathlib import Path

NOTEBOOK_T0 = time.time()

# Wheelhouse cp312 ucundur; Python 3.13 image-de pip 'not a supported wheel' verir (v1 bu sebebden dusdu)
assert sys.version_info[:2] == (3, 12), f'Python 3.12 lazımdır, bu image {sys.version.split()[0]} verir — kernel-metadata docker_image yoxla'

# Umumi meqsed gpunun tam semereli islemesi yolundadir
for k, v in {
    'TRANSFORMERS_NO_TF': '1',
    'TRANSFORMERS_NO_FLAX': '1',
    # transformers librarysi huggingface ile isleyir, internetden hecne cekmeye ehtiyac yoxdur
    'TRANSFORMERS_OFFLINE': '1',
    'VLLM_NO_USAGE_STATS': '1',
    'VLLM_WORKER_MULTIPROC_METHOD': 'spawn',
    # Modelin gpuya yuklenmesi uzun cekə biler
    'VLLM_ENGINE_READY_TIMEOUT_S': '1200',
    'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS': '1',
    'NCCL_DEBUG': 'WARN',
    'LITELLM_LOCAL_MODEL_COST_MAP': 'True',
    'LITELLM_TELEMETRY': 'False',
    'LITELLM_LOG': 'WARNING',
    # vLLM lokal openai api serveri qaldirir, acar teleb olunur ve saxtasi yaradilir
    'OPENAI_API_KEY': 'EMPTY',
    'LOCAL_API_KEY': 'EMPTY',
    'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
    'OTEL_SDK_DISABLED': 'true',
    'OTEL_PYTHON_DISABLED': 'true',
}.items():
    os.environ[k] = v


def configure_logging():
    for name in ('LiteLLM', 'LiteLLM Router', 'LiteLLM Proxy', 'litellm', 'httpx', 'httpcore',
                 'openai', 'urllib3', 'opentelemetry', 'opentelemetry.context'):
        lg = logging.getLogger(name)
        lg.setLevel(logging.WARNING)
        if 'litellm' in name.lower():
            lg.propagate = False
            lg.handlers.clear()


configure_logging()

# Wheelhouse qovluğunu avtomatik tapırıq (path deyisse de isleyir)
WHEELHOUSE = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
if not any(WHEELHOUSE.glob('*.whl')):
    candidates = sorted({Path(p).parent for p in glob.glob('/kaggle/input/**/*.whl', recursive=True)})
    assert candidates, 'Heç bir .whl tapılmadı — wheelhouse dataseti Add Input ilə əlavə olunmayıb!'
    WHEELHOUSE = candidates[0]
print('Wheelhouse:', WHEELHOUSE)

# Broken cutlass .pth hooks import xetasi verir — silirik
for pat in ('/usr/local/lib/python*/dist-packages/*cutlass*.pth',
            '/usr/local/lib/python*/site-packages/*cutlass*.pth'):
    for pth in glob.glob(pat):
        try:
            os.unlink(pth)
        except OSError:
            pass

# Kaggle dataset upload '+cu128' isaresini silir — geri qaytaririq
tmp = Path('/tmp/wheelhouse'); tmp.mkdir(parents=True, exist_ok=True)
for w in WHEELHOUSE.glob('*.whl'):
    if 'cutlass' in w.name.lower():
        continue
    name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
    if not (tmp / name).exists():
        shutil.copyfile(w, tmp / name)

subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall',
                *sorted(map(str, tmp.glob('*.whl')))], check=True)
importlib.invalidate_caches()
configure_logging()
print('Paketlər quraşdırıldı')
