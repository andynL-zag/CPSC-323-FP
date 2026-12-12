#TODO: PRINT GRAPH OF ANALYSIS
"""
Name: Liya Tekie, Daisy, Andyn
Date: December 6, 2026
Course: CPSC 323 Final Project

ML-Graph Analysis
Functions to create a graph of test results for analysis
"""

import matplotlib.pyplot as plt 
import pandas as pd
import csv 

def plot_data(data):
    data.plot(kind='bar', x='Model', y='CV MAE')
    plt.show()
    plt.savefig('data/modelplot.png')