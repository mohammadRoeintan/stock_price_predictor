
import pandas as pd
import numpy as np


def ds(dataset):

    dataset = macd(dataset)

    dataset = dataset.join(relative_strength_index(dataset))

    for i in np.array([30, 40, 50]):
        dataset = bollinger_bands(dataset, i)

    for i in np.array([30, 40, 50]):
        dataset = sma(dataset, i)

    for i in np.array([30, 40, 50]):
        dataset = ema(dataset, i)


    for i in np.array([30, 40, 50]):
        dataset = william_r(dataset, i)

    return dataset


def sma(df, n):
    sma_n=pd.Series(df['<CLOSE>'].rolling(window=n).mean())
    sma = pd.Series(sma_n, name='sma_' + str(n))
    df = df.join(sma)
    return df


def ema(df,n):
    ema_n = pd.Series.ewm(df['<CLOSE>'], span=n).mean()
    ema_n = pd.Series(ema_n, name='ema_' + str(n))
    df = df.join(ema_n)
    return df


def macd(df, n_fast=26, n_slow=12):
    EMAfast = pd.Series(df['<CLOSE>'].ewm(span=n_fast, min_periods=n_slow).mean())
    EMAslow = pd.Series(df['<CLOSE>'].ewm(span=n_slow, min_periods=n_slow).mean())
    MACD = pd.Series(EMAfast - EMAslow, name='MACD_' + str(n_fast) + '_' + str(n_slow))
    MACDsign = pd.Series(MACD.ewm(span=9, min_periods=9).mean(), name='MACDsign_' + str(n_fast) + '_' + str(n_slow))
    MACDdiff = pd.Series(MACD - MACDsign, name='MACDdiff_' + str(n_fast) + '_' + str(n_slow))
    df = df.join(MACD)
    df = df.join(MACDsign)
    df = df.join(MACDdiff)
    return df


def relative_strength_index(df, n=14):

    i = 0
    UpI = [0]
    DoI = [0]
    while i + 1 <= df.index[-1]:
        UpMove = df.loc[i + 1, '<HIGH>'] - df.loc[i, '<HIGH>']
        DoMove = df.loc[i, '<LOW>'] - df.loc[i + 1, '<LOW>']
        if UpMove > DoMove and UpMove > 0:
            UpD = UpMove
        else:
            UpD = 0
        UpI.append(UpD)
        if DoMove > UpMove and DoMove > 0:
            DoD = DoMove
        else:
            DoD = 0
        DoI.append(DoD)
        i = i + 1
    UpI = pd.Series(UpI)
    DoI = pd.Series(DoI)
    PosDI = pd.Series(UpI.ewm(span=n, min_periods=n).mean())
    NegDI = pd.Series(DoI.ewm(span=n, min_periods=n).mean())
    RSI = pd.Series(PosDI / (PosDI + NegDI), name='RSI_' + str(n))
    return RSI


def william_r(df, n):
    high = df['<HIGH>'].rolling(window=n).max()
    low = df['<LOW>'].rolling(window=n).min()
    william = pd.Series((high - df['<CLOSE>']) / (high - low), name='William%R_' + str(n)) * -100.
    df = df.join(william)
    return df


def bollinger_bands(df, n):
    MA = pd.Series(df['<CLOSE>'].rolling(window=n, min_periods=n).mean())
    MSD = pd.Series(df['<CLOSE>'].rolling(window=n, min_periods=n).std())
    b1 = 4 * MSD / MA
    B1 = pd.Series(b1, name='BollingerB_' + str(n))
    df = df.join(B1)
    b2 = (df['<CLOSE>'] - MA + 2 * MSD) / (4 * MSD)
    B2 = pd.Series(b2, name='Bollinger%b_' + str(n))
    df = df.join(B2)
    return df



