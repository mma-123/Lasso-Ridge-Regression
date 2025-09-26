#!/usr/bin/env python
# coding: utf-8

# In[5]:


import pandas as pd
import numpy as np

#Import Graphical plotting libraries
import seaborn as sns
import matplotlib.pyplot as plt
get_ipython().run_line_magic('matplotlib', 'inline')

#Import Linear Regression Machine Learning Libraries
from sklearn import preprocessing
#from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score


# In[6]:


data = pd.read_csv(r"C:\Users\smak_\Desktop\NareshITechnologies\MachineLearning-Sep19th\mywork\Sep25th-regularizationTechnique-lasso&ridgeModel\car-mpg.csv")
data.head()


# In[11]:


# Drop car name
# Replace origin into 1,2,3.. dont forget get_dummies
#Replace ? with NAN
# Replcae all NAN with Median

data = data.drop(['car_name'], axis = 1)
data['origin'] = data['origin'].replace({1: 'america', 2: 'europe', 3:'asia'})
data =pd.get_dummies(data, columns = ['origin'], dtype = int)
data = data.replace('?', np.nan)


# In[14]:


data = data.apply(pd.to_numeric, errors = 'ignore')

# Fill missing values with median only for numeric columns
numeric_cols = data.select_dtypes(include = [np.number]).columns
data[numeric_cols] = data[numeric_cols].apply(lambda x: x.fillna(x.median()))


# In[15]:


data.head()


# # Model Bbuilding

# In[22]:


x = data.drop(['mpg'], axis = 1)  # Independent variable
y = data[['mpg']] # Dependent Variable


# # Scaling the data

# In[23]:


x_s = preprocessing.scale(x)
x_s = pd.DataFrame(x_s, columns = x.columns) # Converting scaled data into dataframe

y_s = preprocessing.scale(y)
y_s = pd.DataFrame(y_s, columns = y.columns) # Ideally train, test data should be in columns


# In[24]:


x_s


# In[25]:


y_s


# # Split into train and Test set

# In[27]:


x_train, x_test, y_train, y_test = train_test_split (x_s, y_s, test_size = 0.20, random_state = 0)
x_train.shape


# # Simple Linear Model

# In[29]:


# Fit Simple Linear Model and find Coefficient


# In[30]:


regression_model = LinearRegression()
regression_model.fit(x_train, y_train)

for idx, col_name in enumerate(x_train.columns):
    print('The coefficent for {} is {}'.format(col_name, regression_model.coef_[0][idx]))

intercept = regression_model.intercept_[0]
print('The intercept is {}'. format(intercept))


# # Regularized Ridge Regression

# In[34]:


# Alpha factor here is lambda(plenty term) which helps to reduce the magnitude of coeff

ridge_model = Ridge(alpha = 0.4)
ridge_model.fit(x_train, y_train)

print('Ridge Model coef: {}'. format(ridge_model.coef_))



# # Regularized Lasso Regression

# In[36]:


# Alpha factor here is lambda(plenty term) which helps to reduce the magnitude of coeff

lasso_model = Lasso(alpha = 0.1)
lasso_model.fit(x_train, y_train)

print('Lasso Model coef: {}'. format(lasso_model.coef_))

