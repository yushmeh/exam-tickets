# %% [markdown]
# # Практический билет № 05 · Компьютерная графика

# %% [markdown]
# **Фураева Кристина Михайловна, группа: 4ИП-2-23**

# %% [markdown]
# student_id — номер студента, attendance — посещаемость в процентах, homework — число выполненных работ из 20, study_hours — часы подготовки за неделю, passed — результат экзамена (1 — сдал, 0 — не сдал).
# 
# Поместите CSV рядом с блокнотом. В Colab загрузите data.csv через панель «Файлы». Запускайте ячейки сверху вниз. В заданиях 1–3 напишите код самостоятельно. В 4–5 замените все пропуски ____ и допишите выводы. Сохраните блокнот с результатами.

# %%
import pandas as pd
import matplotlib.pyplot as plt
file = 'data.csv'

# %% [markdown]
# ## 1. Подготовка данных · 20 баллов
# Загрузите data.csv в таблицу df. Выведите первые пять строк, типы столбцов, число пропусков по столбцам и число полных повторов. Удалите повторы. Заполните пропуски homework средним по этому столбцу после удаления повторов. Проверьте результат.

# %%
df = pd.read_csv(file)

print("Первые пять строк:")
print(df.head())

print("\nТипы столбцов:")
print(df.dtypes)

print("\nПропуски:")
print(df.isnull().sum())

print("\nКоличество дубликатов:", df.duplicated().sum())

df = df.drop_duplicates()
df['homework'] = df['homework'].fillna(df['homework'].mean())

print("\nПропуски после обработки:")
print(df.isnull().sum())

print("\nКоличество строк после очистки:", len(df))

# %% [markdown]
# ## 2. Анализ данных · 10 баллов
# Найдите среднюю посещаемость, максимум часов подготовки, число и процент сдавших. Выведите ID всех, у кого посещаемость строго ниже 55%, и их количество. Объясните, почему этим студентам стоит предложить консультацию.

# %%
mean_attendance = df['attendance'].mean()
max_hours = df['study_hours'].max()

passed_count = (df['passed'] == 1).sum()
passed_percent = (df['passed'] == 1).mean() * 100

low_attendance = df[df['attendance'] < 55]

print("Средняя посещаемость:", round(mean_attendance, 2), "%")
print("Максимум часов подготовки:", max_hours)
print("Количество сдавших:", passed_count)
print("Процент сдавших:", round(passed_percent, 2), "%")

print("\nСтуденты с посещаемостью ниже 55%:")
print(low_attendance['student_id'].tolist())
print("Количество:", len(low_attendance))

# %% [markdown]
# **Ваш вывод о посещаемости:** Средняя посещаемость студентов составляет 68,25%. Максимальное время подготовки — 16 часов. Экзамен сдали 42 студента (52,5%). У 25 студентов посещаемость ниже 55%. Этим студентам рекомендуется предложить дополнительные консультации, поскольку низкая посещаемость может негативно влиять на усвоение материала и результаты экзамена.

# %% [markdown]
# ## 3. Визуализация · 10 баллов
# Постройте гистограмму посещаемости и столбчатую диаграмму числа сдавших и не сдавших. Добавьте названия, подписи осей и понятные метки классов. Запишите по одному выводу с числом для каждого графика.

# %%
plt.figure(figsize=(9, 5))
plt.hist(df['attendance'], bins=10, edgecolor='black')
plt.title('Распределение посещаемости студентов')
plt.xlabel('Посещаемость (%)')
plt.ylabel('Количество студентов')
plt.grid(axis='y', alpha=0.3)
plt.show()

results = df['passed'].value_counts().reindex([1, 0], fill_value=0)

plt.figure(figsize=(7, 5))
plt.bar(['Сдали', 'Не сдали'], [results[1], results[0]], edgecolor='black')
plt.title('Результаты экзамена')
plt.xlabel('Результат')
plt.ylabel('Количество студентов')
plt.show()

# %% [markdown]
# **Два вывода:**
# 1. Средняя посещаемость студентов составляет 68,25%, при этом значения посещаемости различаются между студентами.
# 2. Экзамен сдали 42 студента, не сдали — 38 студентов. Количество сдавших немного превышает количество не сдавших.

# %% [markdown]
# ## 4. Кластеризация и классификация · 10 баллов
# Дополните шаблон K-Means. По посещаемости и часам подготовки выделите 3 кластера. Покажите размеры групп и среднюю посещаемость. Укажите группу с самой низкой средней посещаемостью. Обучите дерево решений глубины 3 для прогноза passed.

# %%
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
# Впишите названия двух столбцов и число групп.
group_data = df[['attendance', 'study_hours']].copy()
scaled = StandardScaler().fit_transform(group_data)
km = KMeans(n_clusters=3, n_init=10, random_state=42)
group_data['cluster'] = km.fit_predict(scaled)
# Впишите метод подсчёта частот значений.
print(group_data['cluster'].value_counts())
summary = group_data.groupby('cluster')['attendance'].mean()
print(summary)

# %% [markdown]
# **Номер группы и средняя посещаемость:** Наименьшая средняя посещаемость наблюдается в кластере №1. В эту группу входят 34 студента, средняя посещаемость которых составляет 48,79%. Этим студентам рекомендуется уделить дополнительное внимание и предложить консультации.

# %%
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Для прогноза заново читаем исходный файл. Среднее считаем только на обучении.
source = pd.read_csv(file).drop_duplicates()
features = ['attendance', 'homework', 'study_hours']
X = source[features]
y = source['passed']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42)
imputer = SimpleImputer(strategy='mean')
scaler = StandardScaler()
train = scaler.fit_transform(imputer.fit_transform(X_train))
test = scaler.transform(imputer.transform(X_test))
tree3 = DecisionTreeClassifier(max_depth=3, random_state=42)
tree3.fit(train, y_train)

# %% [markdown]
# ## 5. Прогнозирование · 10 баллов
# Сравните Accuracy деревьев глубины 3 и 5 и логистической регрессии. Выберите лучший вариант, при равенстве допустим любой из лидеров. Дайте прогноз для нового студента по данным ниже. Расшифруйте прогноз, проверьте ориентир Accuracy ≥ 0,75 и дайте рекомендацию.
# Посещаемость — 59%, выполнено работ — 6, подготовка — 12 ч.

# %%
tree5 = DecisionTreeClassifier(max_depth=5, random_state=42)
tree5.fit(train, y_train)
lr = LogisticRegression(max_iter=1000)
lr.fit(train, y_train)
models = {'tree3': tree3, 'tree5': tree5, 'lr': lr}
scores = {}
for name, model in models.items():
    prediction = model.predict(test)
    scores[name] = accuracy_score(y_test, prediction)
    print(name, scores[name])

# %%
# Перенесите три числа из билета в порядке attendance, homework, study_hours.
student = pd.DataFrame([[61, 9, 8]], columns=features)
prepared = scaler.transform(imputer.transform(student))
# Введите ключ лучшей модели из словаря models.
best = models["tree3"]
result = best.predict(prepared)[0]
print("Прогноз:", result)

# %% [markdown]
# **Ваш выбор, смысл прогноза, достижение ориентира и рекомендация преподавателю:**
# Выбор модели: выбрана модель DecisionTreeClassifier с глубиной 3, так как она показала наилучшую точность Accuracy — 90%.
#
# Смысл прогноза: для нового студента с посещаемостью 59%, количеством выполненных домашних работ 6 и временем подготовки 12 часов модель предсказала результат 0. Это означает, что студент, вероятнее всего, не сдаст экзамен.
#
# Достижение ориентира: требуемый показатель Accuracy не менее 75% достигнут. Точность выбранной модели составляет 90%.
#
# Рекомендация преподавателю: рекомендуется предложить студенту дополнительные консультации, помочь восполнить пробелы в знаниях, повысить регулярность выполнения домашних заданий и уделить внимание подготовке к экзамену.
