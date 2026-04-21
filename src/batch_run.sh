#echo"run config"
#python run_inversion.py -c config.yml -f 1 -o 0.1


echo "run loop SBF1O10SD100_MEAN"
python run_inversion.py -c config_SBF1O10SD100_MEAN.yml -f 1 -o 0.5

echo "run loop SBF1O10SD100_I03"
python run_inversion.py -c config_SBF1O10SD100_I03.yml -f 1 -o 0.5

echo "run loop SBF1O10SD100_I02"
python run_inversion.py -c config_SBF1O10SD100_I02.yml -f 1 -o 0.5

echo "run loop SBF1O10SD100_I015"
python run_inversion.py -c config_SBF1O10SD100_I015.yml -f 1 -o 0.5

echo "run loop SBF1O10SD100_I025"
python run_inversion.py -c config_SBF1O10SD100_I025.yml -f 1 -o 0.5

echo "run loop SBF1O10SD100_D02"
python run_inversion.py -c config_SBF1O10SD100_D02.yml -f 1 -o 0.5

echo "run loop SBF1O10SD100_D03"
python run_inversion.py -c config_SBF1O10SD100_D03.yml -f 1 -o 0.5

echo "run loop SBF1O10SD100_D025"
python run_inversion.py -c config_SBF1O10SD100_D025.yml -f 1 -o 0.5

echo "run loop SBF1O10SD100_D015"
python run_inversion.py -c config_SBF1O10SD100_D015.yml -f 1 -o 0.5


#echo "run SBF2O01"
#python run_inversion.py -c config_SBF2O01.yml -f 2 -o 0.1

echo "run SBF2O02"
python run_inversion.py -c config_SBF2O02.yml -f 2 -o 0.2

echo "run SBF2O05"
python run_inversion.py -c config_SBF2O05.yml -f 2 -o 0.5

#echo "run SBF3O01"
#python run_inversion.py -c config_SBF3O01.yml -f 3 -o 0.1

#echo "run SBF3O02"
#python run_inversion.py -c config_SBF3O02.yml -f 3 -o 2

echo "run SBF3O05"
python run_inversion.py -c config_SBF3O05.yml -f 3 -o 0.5

#echo "run SBF4O01"
#python run_inversion.py -c config_SBF4O01.yml -f 4 -o 0.1

#echo "run SBF4O02"
#python run_inversion.py -c config_SBF4O02.yml -f 4 -o 2

echo "run SBF4O05"
python run_inversion.py -c config_SBF4O05.yml -f 4 -o 0.5

#echo "run SBF2O05SD050"
#python run_inversion.py -c config_SBF2O05SD050.yml -f 2 -o 0.5

#echo "run SBF2O05SD100"
#python run_inversion.py -c config_SBF2O05SD100.yml -f 2 -o 0.5

echo "run SBF2O10"
python run_inversion.py -c config_SBF2O10.yml -f 2 -o 1

echo "run SBF2O20"
python run_inversion.py -c config_SBF2O20.yml -f 2 -o 2

echo "run SBF2O50"
python run_inversion.py -c config_SBF2O50.yml -f 2 -o 5

