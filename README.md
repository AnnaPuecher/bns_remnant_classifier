Library to run ClassifierA and ClassifierB from Phys.Rev.D 110 (2024) 12, 123038.
The classifiers take as input the parameters of a BNS system (total mass in the source frame, mass ratio, mass-weighted tidal deformability, and effective spin) and predict the remnant formed after the merger.

**Classifier A** distinguishes between:
- probbaility of prompt collapse to black hole
- probbaility of forming a neutron-star remnant

**Classifier B** distinguishes betwee:
- probabioity of prompt collapse to black hole
- probability of forming a hyper-massive neutron star
- probability of forming a long-lived neutron star

Application possible both to parameters posterior samples and low-latency point estimates.
Marginalizes over equation of state when tidal information not available.

Documentation: https://bns-remnant-classifier.readthedocs.io/en/latest/api.html
