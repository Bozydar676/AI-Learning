import numpy as np

values = [ 60 , 3 , 10 ]
weights = [ 8000 , 15000 , -1000 ]
bias = 50000

predictions = np . dot ( values , weights ) + bias
# np.dot to jest mmnozenie macierzy i sumowanie jej wartosci
print ( predictions )