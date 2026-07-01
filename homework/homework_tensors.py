import torch

print("=" * 50)
print("1.1 Создание тензоров")
print("=" * 50)

tensor_random = torch.rand(3, 4)
print(f"Случайный тензор 3x4:\n{tensor_random}\n")

tensor_zeros = torch.zeros(2, 3, 4)
print(f"Тензор 2x3x4 из нулей:\n{tensor_zeros}\n")

tensor_ones = torch.ones(5, 5)
print(f"Тензор 5x5 из единиц:\n{tensor_ones}\n")

tensor_arange = torch.arange(16).reshape(4, 4)
print(f"Тензор 4x4 с числами 0-15:\n{tensor_arange}\n")


print("=" * 50)
print("1.2 Операции с тензорами")
print("=" * 50)

A = torch.randn(3, 4)
B = torch.randn(4, 3)
print(f"A (3x4):\n{A}\n")
print(f"B (4x3):\n{B}\n")

A_T = A.T
print(f"Транспонирование A:\n{A_T}\n")

mat_mul = A @ B
print(f"Матричное умножение A @ B:\n{mat_mul}\n")

elem_mul = A * B.T
print(f"Поэлементное умножение A * B.T:\n{elem_mul}\n")

sum_all = A.sum()
print(f"Сумма всех элементов A: {sum_all}\n")


print("=" * 50)
print("1.3 Индексация и срезы")
print("=" * 50)

C = torch.arange(125).reshape(5, 5, 5).float()
print(f"Тензор 5x5x5 (первый слой):\n{C[0]}\n")

first_row = C[0, 0, :]
print(f"Первая строка: {first_row}\n")

last_col = C[0, :, -1]
print(f"Последний столбец (первый слой): {last_col}\n")

center_2x2 = C[1:3, 1:3, 0]
print(f"Подматрица 2x2 из центра (слой 0):\n{center_2x2}\n")

even_elements = C[::2, ::2, ::2]
print(f"Все элементы с четными индексами:\n{even_elements}\n")


print("=" * 50)
print("1.4 Работа с формами")
print("=" * 50)

D = torch.arange(24)
print(f"Исходный тензор (24 элемента): {D}\n")

print(f"Форма 2x12:\n{D.reshape(2, 12)}\n")
print(f"Форма 3x8:\n{D.reshape(3, 8)}\n")
print(f"Форма 4x6:\n{D.reshape(4, 6)}\n")
print(f"Форма 2x3x4:\n{D.reshape(2, 3, 4)}\n")
print(f"Форма 2x2x2x3:\n{D.reshape(2, 2, 2, 3)}\n")
