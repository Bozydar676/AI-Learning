import numpy as np

scalar = np . array ( [ 5 ] )
vector = np . array ( [ 2 , 4 , 6 ] )
matrix = np . array ( [ [ 1 , 3 , 6 ] , [ 4 , 5 , 7 ] ] )
tensor = np . zeros ( (3 , 224 , 225 ) )

for x in [ scalar , vector , matrix , tensor ] :
    print ( x.ndim , x.shape , x.dtype )