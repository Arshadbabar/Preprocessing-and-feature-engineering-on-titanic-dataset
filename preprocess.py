import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler,MinMaxScaler

df=pd.read_csv(r'C:\Users\HP\Desktop\Prepro_Feng\data\tested.csv')
print(df.head())

# shape of dataset
df.shape

# Duplication in dataset
print(df.duplicated().sum())

# Survived count
df['Survived'].value_counts()

# Null Values
print(df.isnull().sum())

# drop column containing nulls
df.drop(columns=['Cabin'],inplace=True)

df.fillna({'Age': df['Age'].median()}, inplace=True)
df.fillna({'Fare': df['Fare'].median()}, inplace=True)

df.isnull().sum()

# categorical scaling

df.select_dtypes(include=['object']).columns
df=pd.get_dummies(df,columns=['Sex','Embarked'],drop_first=True)
df.head()

# Extract feature from existing ones
df['FamilySize']=df['SibSp']+df['Parch']+1

def family_group(size):
    if size == 1:
        return 'Alone'
    elif size <= 4:
        return 'Small'
    else:
        return 'Large'

df['FamilyGroup'] = df['FamilySize'].apply(family_group)
df['FamilyGroup'].value_counts()

df['Title'] = df['Name'].str.extract(r'([A-Za-z]+)\.', expand=False)
df['Title'] = df['Title'].replace(
    ['Col','Don','Dr','Rev','Dona','Ms'],
    'Rare'
)

df['Title'] = df['Title'].replace({'Mrs': 'Miss', 'Ms': 'Miss', 'Mme': 'Mrs'})

# Drop feature after feature extraction
df.drop(columns=['PassengerId','Name','Ticket'],inplace=True)

# Scaling
df['Fare'].skew()
scaler = StandardScaler()

df['Age'] = scaler.fit_transform(df[['Age']])

minmax=MinMaxScaler()
df['Fare']=minmax.fit_transform(df[['Fare']])

print(df.head())

# Visualization of Survived
plt.figure(figsize=(8,4))
sns.countplot(x='Survived',data=df,hue='Survived')
plt.legend(title=('survived=1,not survived=0'))

plt.show()