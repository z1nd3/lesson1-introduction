import torch
import time


def measure_time(func, *args, device='cpu', n_runs=10):
    """Измеряет время выполнения функции на указанном устройстве."""
    if device == 'cuda' and not torch.cuda.is_available():
        return None

    if device == 'cuda':
        # Прогрев
        func(*args)
        torch.cuda.synchronize()

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        for _ in range(n_runs):
            func(*args)
        end_event.record()
        torch.cuda.synchronize()

        return start_event.elapsed_time(end_event) / n_runs
    else:
        start = time.perf_counter()
        for _ in range(n_runs):
            func(*args)
        end = time.perf_counter()
        return (end - start) / n_runs * 1000


def create_matrices():
    """Создает тестовые матрицы разных размеров."""
    return [
        ("64x1024x1024", torch.randn(64, 1024, 1024)),
        ("128x512x512", torch.randn(128, 512, 512)),
        ("256x256x256", torch.randn(256, 256, 256)),
    ]


def matmul_op(a, b):
    return torch.matmul(a, b)


def add_op(a, b):
    return a + b


def mul_op(a, b):
    return a * b


def transpose_op(a):
    return a.transpose(-2, -1)


def sum_op(a):
    return a.sum()


def run_benchmark():
    """Запускает бенчмарки и выводит результаты."""
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()

    matrices = create_matrices()

    operations = [
        ("Матричное умножение", matmul_op, lambda a, a2: (a, a.transpose(-2, -1))),
        ("Поэлементное сложение", add_op, lambda a, a2: (a, a2)),
        ("Поэлементное умножение", mul_op, lambda a, a2: (a, a2)),
        ("Транспонирование", transpose_op, lambda a, a2: (a,)),
        ("Сумма элементов", sum_op, lambda a, a2: (a,)),
    ]

    all_results = []

    for mat_name, mat in matrices:
        print(f"\n{'=' * 60}")
        print(f"Размер матрицы: {mat_name}")
        print(f"{'=' * 60}")
        print(f"{'Операция':<22} | {'CPU (мс)':>9} | {'GPU (мс)':>9} | {'Ускорение':>10}")
        print("-" * 60)

        mat_gpu = mat.cuda() if torch.cuda.is_available() else None

        for op_name, op_func, args_fn in operations:
            cpu_time = measure_time(op_func, *args_fn(mat, mat), device='cpu')

            if torch.cuda.is_available():
                gpu_args = args_fn(mat_gpu, mat_gpu)
                gpu_time = measure_time(op_func, *gpu_args, device='cuda')
                speedup = cpu_time / gpu_time if gpu_time and gpu_time > 0 else 0
                print(f"{op_name:<22} | {cpu_time:>9.2f} | {gpu_time:>9.2f} | {speedup:>8.1f}x")
            else:
                print(f"{op_name:<22} | {cpu_time:>9.2f} | {'N/A':>9} | {'N/A':>10}")

    print(f"\n{'=' * 60}")
    print("Анализ результатов:")
    print("-" * 60)
    print("- Матричные операции (matmul) получают наибольшее ускорение на GPU")
    print("- Простые поэлементные операции ускоряются меньше")
    print("- При передаче данных CPU->GPU есть накладные расходы на копирование")
    print("- GPU эффективен для больших размерностей и batch-операций")


if __name__ == "__main__":
    run_benchmark()
