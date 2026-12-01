# animate.py

To run animate.py, called it from the command line with 3 optional parameters:

`python .\animate.py --seed SEED --N N --init-cond INITIAL_CONDITION`

The default values are seed=0, N=64, init-cond = None
The values for init_cond are "bipolar" and "unscaled". 
- bipolar scales each grid point to be 1 or -1
- unscaled does not use the epsilon parameter

Example call:
`python .\animate.py --seed 42 --N 128 --init-cond bipolar`

The script will generate an html file in the HW5 directory, and also open the html in a browser, displaying the interactive animation.