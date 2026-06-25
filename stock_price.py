
import keras
from keras.models import Sequential
from keras.layers import Dense, Activation
from keras.layers import LSTM
from keras.layers import Dropout
from keras.models import model_from_json

import pandas as pd
import numpy as np


from sklearn.preprocessing import MinMaxScaler


import matplotlib.pyplot as plt
import indicators


seed = 7
np.random.seed(seed)

number_of_predict_day = 30
train_split_data = 0.90
batch_size = 30
epoch = 500
SAHAM_NAME = 'S Tehran.Const'
MODEL_NAME = SAHAM_NAME

d = pd.read_csv('data/{}.csv'.format(SAHAM_NAME))
d = d.sort_values(by=['<DTYYYYMMDD>'],ascending=True, axis=0)
d.to_csv(path_or_buf='data/{}.csv'.format(SAHAM_NAME), index=False)
dataset = pd.read_csv('data/{}.csv'.format(SAHAM_NAME))
dataset = dataset.drop(['<TICKER>','<FIRST>','<VALUE>','<OPENINT>','<PER>','<LAST>','<DTYYYYMMDD>'], axis=1)

dataset=indicators.ds(dataset)


def difference(df, lag=1):
    return df.diff(lag)


def lag(df, l=1):
    return df.shift(l)





closet='Close_t+' + str(number_of_predict_day)
dcloset='dClose_t+' + str(number_of_predict_day)
for i in [number_of_predict_day]:
    df = pd.Series(lag(dataset['<CLOSE>'], -i).values.flatten(), name=closet)
    dataset = dataset.join(df)

for i in [number_of_predict_day]:
    df = pd.Series(difference(dataset['<CLOSE>'], -i).values.flatten(), name=dcloset)
    dataset = dataset.join(df)


m, n = dataset.shape

train_size = int(train_split_data * m)
test_size = m - train_size


fig = plt.figure(figsize=(15, 5))
plt.plot(dataset['<CLOSE>'].values,label='test')
plt.plot(dataset['<CLOSE>'][0:train_size].values,label='train')
plt.title('Closing Price')
plt.legend(loc = 'upper left')
plt.grid()
fig.tight_layout()
plt.savefig('result/{}_price.pdf'.format(SAHAM_NAME), format='pdf')
plt.show()


dataset[closet] = dataset[closet].fillna(dataset[closet].iloc[-number_of_predict_day - 1])
dataset[dcloset] = dataset[dcloset].fillna(dataset[dcloset].iloc[-number_of_predict_day - 1])

sentinel = -0.123456
dataset.fillna(value=sentinel, inplace=True)


dataset.to_csv(path_or_buf='dataset/{}_complete.csv'.format(SAHAM_NAME), index=False)


train, test = dataset.iloc[0:train_size, :], dataset.iloc[train_size:m, :]


scaler_y = MinMaxScaler(feature_range=(0, 1))
dataset[closet] = scaler_y.fit_transform(np.array(dataset[closet]).reshape(-1,1))

X_train = train.drop([closet], axis=1)
X_test = test.drop([closet], axis=1)


y_train = train[closet]
y_test = test[closet]


scaler = MinMaxScaler(feature_range=(0, 1))

X_train_sc = scaler.fit_transform(X_train)

X_test_sc = scaler.transform(X_test)





mX, nX = X_train.shape
mY, = y_train.shape

time_steps = 1
X_train_sc = np.reshape(X_train_sc, (mX, time_steps,nX))
X_test_sc = np.reshape(X_test_sc, (X_test_sc.shape[0], time_steps, nX))


y_train = np.array(y_train).reshape(mY,1)
y_test = np.array(y_test).reshape(-1, 1)


try:
    json_file = open('models/{}_model.json'.format(MODEL_NAME), 'r')
    loaded_model_json = json_file.read()
    json_file.close()
    model = model_from_json(loaded_model_json)
    model.load_weights('models/{}_model.h5'.format(MODEL_NAME))

except FileNotFoundError:
    model = Sequential()
    model.add(LSTM(nX,input_shape=(time_steps, nX), return_sequences=True,activation='relu'))
    model.add(Dropout(0.2))
    model.add(LSTM(nX))
    model.add(Dropout(0.2))
    model.add(Dense(1))
    model.add(Activation('tanh'))
    model.compile(loss='mse', optimizer='adamax', metrics=['mse', 'mae'])
    model.summary()
    model.fit(X_train_sc, y_train, epochs=epoch, batch_size=batch_size, verbose=2)
    model_json = model.to_json()
    with open('models/{}_model.json'.format(MODEL_NAME), 'w') as json_file:
        json_file.write(model_json)
    model.save_weights('models/{}_model.h5'.format(MODEL_NAME))



y_test_orig = pd.DataFrame(y_test, columns=[closet])
y_test_orig = scaler_y.inverse_transform(y_test_orig)
y_test_orig = pd.DataFrame(y_test_orig, columns=[closet], index=test.index)

y_hat = model.predict(X_test_sc, batch_size=batch_size)
y_hat = scaler_y.inverse_transform(y_hat)
y_hat = pd.DataFrame(y_hat.flatten(), index=test.index)



fig = plt.figure(figsize=(15, 5))
plt.plot(pd.DataFrame(test['<CLOSE>'].values, index=y_test_orig.index + -number_of_predict_day), linewidth=2.75,label='True test data')
plt.plot(y_test_orig, label='True lookforward')
plt.plot(y_hat, label='Predicted lookforward')
plt.legend(loc = 'upper left')
plt.grid(True)
plt.ylabel('Price in IRR')
plt.xlabel('Date')
plt.title('Predicted Closing Price')
fig.tight_layout()
plt.savefig('result/{}_prediction.pdf'.format(SAHAM_NAME), format='pdf')
plt.show()


def generate_return(closing_0, closing_30):
    return (closing_30 - closing_0) / closing_0 * 100.

y_last_date = y_hat.iloc[-1, :][0]
y_first_date = y_hat.iloc[len(y_hat) - number_of_predict_day-1][0]

generated_return = generate_return(y_first_date, y_last_date)

file = open('result/{}_return.txt'.format(SAHAM_NAME), 'w')

print('bazdeh SAHAM {0}, dar modate morede nazar : {1:3f}%'.format(SAHAM_NAME, generated_return))
file.write('bazdeh SAHAM {0}, dar modate morede nazar : {1:3f}%'.format(SAHAM_NAME, generated_return))

file.close()

