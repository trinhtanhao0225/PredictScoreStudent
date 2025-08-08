import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from ydata_profiling import ProfileReport
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
data=pd.read_csv("../StudentScore.xls")

# profile=ProfileReport(data,title="Student Score Report", explorative=True)
# profile.to_file("report.html")

target="writing score"

x=data.drop(target,axis=1)
y=data[target]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

numeric_transformer=Pipeline(steps=[
    ("imputer",SimpleImputer(missing_values=-1,strategy="median")),
    ("scaler",StandardScaler())
])

education_values=["some high school","high school","some college","associate's degree","bachelor's degree","master's degree"]
gender_values=["male","female"]
lunch_values=x_train["lunch"].unique()
test_values=x_train["test preparation course"].unique()
ord_transformer=Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("encoder",OrdinalEncoder(categories=[education_values,gender_values,lunch_values,test_values]))
])
nom_transformer=Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("encoder",OneHotEncoder(sparse_output=False))
])
# result=ord_transformer.fit_transform(x_train[["parental level of education","gender","lunch","test preparation course"]])
# for i, j in zip(x_train[["race/ethnicity","gender","lunch","test preparation course"]].values,result):
#     print("Before {}. After {}".format(i,j))


preprocessor=ColumnTransformer(transformers=[
    ("num_feature",numeric_transformer,["reading score","math score"]),
    ("ord_feature",ord_transformer,["parental level of education","gender","lunch","test preparation course"]),
    ("nom_feature",nom_transformer,["race/ethnicity"])
])

reg=Pipeline(steps=[
    ("preprocessor",preprocessor),
    ("model",RandomForestRegressor())
])
# reg.fit(x_train,y_train)
# y_predict=reg.predict(x_test)

# for i,j in zip(y_predict,y_test):
#     print("{}   {}".format(i,j))
#


param ={
    "preprocessor__num_feature__imputer__strategy" : ["median","mean"],
    "model__n_estimators" : [100,200,300],
    "model__criterion" : ["squared_error", "absolute_error","friedman_mse","poisson"]

}
grid_search =RandomizedSearchCV(estimator=reg,param_distributions=param,cv=4,verbose=2, scoring="r2",n_iter=20)
grid_search.fit(x_train,y_train)
y_predict=grid_search.predict(x_test)

print(grid_search.best_estimator_)
print(grid_search.best_score_)
print(grid_search.best_params_)

print("mae : {}".format(mean_absolute_error(y_test,y_predict)))
print("mse : {}".format(mean_squared_error(y_test,y_predict)))
print("r2 : {}".format(r2_score(y_test,y_predict)))