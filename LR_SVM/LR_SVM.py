import numpy as np
import pandas as pd 
import scipy.stats 
import matplotlib.pyplot as plt  
import seaborn as sns

data = pd.read_csv('C:\\Users\\hia14\\OneDrive\\Рабочий стол\\Python\\adult.csv',encoding='utf-8') #считываем csv файл
data.head() 

data.replace('?', np.nan, inplace=True) # меняем '?' на NaN и удаляем напрямую из таблицы
data.dropna(inplace=True)
data.info() # проверяем сколько строк ушло после удаления NaN

# Альтернатива удалению - заполнение "модой" т.е самым популярным значением в солбце.

plt.figure(figsize=(8, 6)) # определяем размер "холста" графика
sns.countplot(data=data, y='education', hue='income', order=data['education'].value_counts().index, palette='coolwarm') # определяем параментры графика
plt.title('Образование и уровень дохода')
plt.show()

plt.figure(figsize=(8, 6))
sns.countplot(data=data, x='gender', hue='income', order=data['gender'].value_counts().index, palette='coolwarm') # определяем параментры графика
plt.title('Гендерная принадлежность и уровень дохода')
plt.show()
data['income'] = data['income'].map({'<=50K': 0, '>50K': 1}) # меняем значение целевой переменной на 0/1
y = data['income'] 

X = data.drop('income', axis=1) 
X = pd.get_dummies(X, columns=['gender', 'workclass', 'education', 'marital-status', 'occupation','relationship', 'race','native-country'], drop_first=True, dtype=int )

from sklearn.model_selection import train_test_split # для разбиения данных на тестовые и обучающие данные
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.linear_model import LogisticRegression # импортируем библиотеку с логистической регрессией
from sklearn.preprocessing import StandardScaler #для маштабирования данных

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_re = LogisticRegression()  
log_re.fit(X_train_scaled, y_train)
log_re_score = log_re.score(X_test_scaled, y_test)
print(f'Точность LogisticRegression(): {log_re_score}')

from sklearn.svm import SVC # импортируем SVC модель

svc_model = SVC()
svc_model.fit(X_train_scaled, y_train)
svc_score = svc_model.score(X_test_scaled, y_test)
print(f'Точность SCV(): {svc_score}')
