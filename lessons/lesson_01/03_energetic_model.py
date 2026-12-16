import numpy as np

def show ( matrix ):
    print(f"Size: {matrix.ndim} , Num of observation: {matrix.shape[0]}, Num of features: {matrix.shape[1]}, Data type: {matrix.dtype}")
    for m in matrix :
        if m[2] < 5 :
            print( f"Below <5 Celcius: {m}" )

def predict ( X , m , b ) :
    prediction = np . dot ( X , m ) + b
    return prediction

def mse ( y_true , y_pred ) :
    mse = np . mean ( ( y_true - y_pred ) ** 2 )
    return mse

def vector_mse ( y_true , y_pred ) :
    vector = np . abs ( y_true - y_pred )
    return vector

# Kolumny: powierzchnia [m2], osoby, temperatura [C]
X = np.array([
 [45, 1, 5],
 [60, 2, 10],
 [80, 3, 0],
 [100, 4, -5],
 [120, 4, 15],
 [55, 2, 20],
 [90, 3, 8],
 [150, 5, -2]
], dtype=float)

show ( X )

# Zmierzone zuzycie energii [kWh/dzien]
y_true = np.array([17, 18, 28, 35, 25, 12, 24, 41],
 dtype=float)

# Model A i model B
w_a = np.array([0.12, 1.8, -0.5])
b_a = 12.0

prediction_a = predict ( X , w_a , b_a )
print ( f"Predictions for model a: { prediction_a }")
print ( f"MSE model a: { mse ( y_true , prediction_a ) }")

w_b = np.array([0.15, 2.0, -0.2])
b_b = 8.0

prediction_b = predict ( X , w_b , b_b )
print ( f"Predictions for model b: { prediction_b  }")
print ( f"MSE model b: { mse ( y_true , prediction_b ) }")

# Nowe budynki, bez zmierzonego zuzycia
X_new = np.array([[70, 2, 3], [110, 4, 12]], dtype=float)

vector_error = vector_mse ( y_true , prediction_a )

for i in range (vector_error.shape[0]) :
    if vector_error[i] >= np.max ( vector_error ) :
        print ( f"Building data: {X[i]}")

print ( f"Error vector: { vector_error }. Max value { np.max ( vector_error ) } " )

prediction_new = predict ( X_new , w_a , b_a )
print ( f"New predictions for model a: { prediction_new }")