# Modelling the dry and wet Iron Combustion in Fluidized Bed Reactors

Models of the iron reduction, wet oxidation and dry oxidation fluidized
bed reactors, built with IDAES for my bachelor thesis


Folder: Description

Reliable_models/: The IDAES models used in the thesis. Lab and Industrial versions
custom_properties/: The thermo and reaction packages the models use.
Plots/Reactor_results/: The sweeps of the three reactors, scripts, data and figures 
Plots/Theory/: Theory diagrams like Baur Glaessner, Cp curves, etc 
Wet_Oxi_Prototype/ : Prototype of the wet oxidation model 
CORAL_Dry_Oxi_Prototype/: Prototype of the dry oxidation model 
Reduction_Kuhn_Prototype/:Prototype of the reduction model.
Industrial_Lab_Scale/: Industrial to lab scaling tests 
Blase_Analysis/: Bubble model tests 
math_models/: Python versions of the oxidation and reduction models.
validations/: IDAES vs CORAL comparisons of the kinetics 
PYTHON_VERSION/: A python BFB reactor based on IDAES (just to test)
Jupyter/: Notebooks of the models and some examples
outputs_energy/:Energy outputs data of the reactors 
energy_summary.py: Script that sums the energy outputs of the reactors 


The thesis models are in `Reliable_models/` and use their thermo and
reactions from `custom_properties/`. The sweeps that produced the thesis
figures are in `Plots/Reactor_results/Scripts/`. The theory figures are in `Plots/Theory/`
