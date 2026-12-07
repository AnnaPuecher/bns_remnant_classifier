"""
Module to run ClassifierA and ClassifierB from Phys.Rev.D 110 (2024) 12, 123038.
The classifiers take as input the parameters of a BNS system and predict the remnant formed after the merger.
Application possible both to parameters posterior samples and low-latency point estimates.
Marginalizes over equation of state when tidal information not available.
If marginalization is requested but no equation of state files are provided, the classifiers by default use
the set of 10^5 equations of state from Phys.Rev.X 15 (2025) 2, 021014, with their probabilities according 
to the constraints in "SetA".
"""

import numpy as np
import joblib
import bilby
import pandas as pd
import logging
import json
from pathlib import Path
from .marginalization import lambdas_from_eos, compute_low_lat_params
from importlib.resources import files
from .logging import logger
from tqdm import tqdm

# Bundled default EoS data (the subset with non-zero probability in set A)
DEFAULT_EOS_DIR = files("bns_remnant_classifier").joinpath("eos_ns_properties_default", "MRL_default")
DEFAULT_EOS_PROB = files("bns_remnant_classifier").joinpath("eos_ns_properties_default", "eos_pos_setA.txt")

def load_classifier_models():

    """
    Function to load the models and scalers for both classifier A and classifier B.

    Returns:
        scalerA: scaler for classifier A
        modelA: classifier model for classifier A
        scalerB: scaler for classifier B
        modelB: classifier model for classifier B
    """

    model_path_A = files("bns_remnant_classifier").joinpath("models", "classifierA_model.pkl")
    with model_path_A.open("rb") as f:
        modelA = joblib.load(f)

    scaler_path_A = files("bns_remnant_classifier").joinpath("models", "scaler_classifierA.pkl")
    with scaler_path_A.open("rb") as f:
        scalerA = joblib.load(f)

    model_path_B = files("bns_remnant_classifier").joinpath("models", "classifierB_model.pkl")
    with model_path_B.open("rb") as f:
        modelB = joblib.load(f)

    scaler_path_B = files("bns_remnant_classifier").joinpath("models", "scaler_classifierB.pkl")
    with scaler_path_B.open("rb") as f:
        scalerB = joblib.load(f)

    return scalerA, modelA, scalerB, modelB
    
def run_classifierA_analysis(xgw, scalerA, modelA, probs=False):

    """
    Function to use ClassifierA. Reads the input features, scales them, and runs ClassifierA.

    Args:
        xgw (dict):  input features (total mass in source frame, mass-weighted tidal deformability, mass ratio, effective inspiral spin)
        probs (bool): if True, returns the probability predicted for each class, if False returns only the most likely class (default False)

    Returns:
        if probs=True: array of per-class probabilities as predicted by the classifier
        if probs=False: tuple (pbh, pns) - probability of prompt collapse to black hole and neutron star remnant respectively, summing over all the predictions
    """
   
    xgw_sc = scalerA.transform(xgw)

    if probs:

        return modelA.predict_proba(xgw_sc)

    else:

        ygw= modelA.predict(xgw_sc)

        ybh = np.sum(ygw==1)
        yns = np.sum(ygw==0)

        pbh = ybh/(ybh+yns)
        pns = yns/(ybh+yns)

        return pbh, pns


def run_classifierB_analysis(xgw, scalerB, modelB, probs=False):

    """
    Function to use ClassifierB. Reads the input features, scales them, and runs ClassifierB.

    Args:
        xgw (dict):  input features (total mass in source frame, mass-weighted tidal deformability, mass ratio, effective inspiral spin)
        probs (bool): if True, returns the probability predicted for each class, if False returns only the most likely class (default False)

    Returns:
        if probs=True: array of per-class probabilities as predicted by the classifier
        if probs=False: tuple (pbh, phmns, plong) - probability prompt collapse to black hole, formation of  ahypermassive NS, or or a long-lived NS, respectively, summing over all the predictions
    """

    xgw_sc = scalerB.transform(xgw)

    if probs:

        return modelB.predict_proba(xgw_sc)

    else:

        ygw= modelB.predict(xgw_sc)

        ybh = np.sum(ygw==1)
        yhmns = np.sum(ygw==2)
        ylong = np.sum(ygw==4)

        pbh = ybh/(ybh+yhmns+ylong)
        phmns = yhmns/(ybh+yhmns+ylong)
        plong = ylong/(ybh+yhmns+ylong)

        return pbh, phmns, plong


def prepare_pos_data(posfile, is_bilby_pos=True, eos_dir=None, eos_prob=None, num_eos=None, compute_lambdas=False, iterator=tqdm):

    """
    Reads a posterior-samples JSON file and assembles the feature set needed
    as classifier input, deriving any missing mass, spin, or tidal
    quantities from what is available. If compute_lambdas=True, it marginalizes lambdas over a set of EoS.

    Args:
        posfile (str or dict): path to a JSON file with posterior samples, or 
          directly a dictionary containing the posterior samples - in that
          case it is used as-is and is_bilby_pos is ignored. Must include
          either 'total_mass_source' and 'mass_ratio', or 'mass_1_source' and
          'mass_2_source', or 'chirp_mass_source' and 'mass_ratio'; and either
          'chi_eff', or 'chi_1' and 'chi_2'.
        is_bilby_pos (bool): if True (default), it assumes that the supplied posterior
          file is the result of a bilby run, it is loaded via the bilby read_in_result
          function, otherwise as a standard `.json` file. Ignored if posfile is
          already a dict.
        eos_dir (str, optional): path to directory with EoS files. Required if
          compute_lambdas is True.
        eos_prob (str, optional): path to file with EoS posterior probabilities.
          Required if compute_lambdas is True.
        num_eos (int or 'all', optional): number of EoS to marginalize over
          (see lambdas_from_eos). Required if compute_lambdas is True.
        compute_lambdas (bool): if True, lambda_tilde is marginalized over the
          EoS set via lambdas_from_eos. If False, lambda_tilde is instead read
          directly from posfile (either as 'lambda_tilde', or computed from
          'lambda_1'/'lambda_2') (default False).
        iterator: allows to pass a custom iterator (default:tqdm)
        

    Returns:
        dict with keys 'Mtot', 'LambdaTilde', 'ChiEff', 'Mratio_fixed', ready
          to be used as classifier input.
        array of mass-weighted tidal deformabilities (lambda_tilde) computed for each 
          sample and for each eos, with the corresponding weight (given by the likeliohood 
          of the respective EoS). It is 'None' in the case of no EoS marginalization.

    Raises:
        ValueError if required mass, spin, or tidal information is missing
          from posfile.
    """

    if isinstance(posfile, dict):
        pos_event = posfile
    else:
        if is_bilby_pos:
            pos_event = bilby.core.result.read_in_result(posfile).posterior
        else:
            with open(posfile, 'r') as file:
                pos_event = json.load(file)

    logger.info("Successfully loaded posteriors.")

    data_keys = pos_event.keys()
    
    if "total_mass_source" not in data_keys:
        if "mass_1_source" in data_keys and "mass_2_source" in data_keys:
            pos_event["total_mass_source"] = pos_event["mass_1_source"] + pos_event["mass_2_source"]
            pos_event["mratio"] = pos_event["mass_2_source"] / pos_event["mass_1_source"]
        elif "chirp_mass_source" in data_keys and "mass_ratio" in data_keys:
            pos_event["total_mass_source"] = bilby.gw.conversion.chirp_mass_and_mass_ratio_to_total_mass(pos_event["chirp_mass_source"], pos_event["mass_ratio"])
        else:
            raise ValueError("No masses values provided in the posteriors file! Either 'total_mass_source' and 'mass_ratio_source', 'chirp_mass_source' and 'mass_ratio', or 'mass_1_source' and 'mass_2_source' are needed.")

    if any(qv > 1 for qv in pos_event["mass_ratio"]):
        raise ValueError("ERROR: mass ratio is assumed as q = m2/m1, so we expect always q <=1")

    if "chi_eff" not in data_keys:

        if "chi_1" in data_keys and "chi_2" in data_keys:
            m1, m2 = bilby.gw.conversion.total_mass_and_mass_ratio_to_component_masses(pos_event["mass_ratio"], pos_event["total_mass"])
            chi_eff = (pos_event["chi_1"] * m1 + pos_event["chi_2"] * m2) / (pos_event["total_mass"])
            pos_event["chi_eff"] = chi_eff
        else:
            raise ValueError("No spin values provided in the posteriors file! Either 'chi_eff', or 'chi_1' and 'chi_2' are needed.")

    lamT_weights = None

    if compute_lambdas:

        if "mass_1_source" in data_keys and "mass_2_source" in data_keys:
            m1 = pos_event["mass_1_source"]
            m2 = pos_event["mass_2_source"]

        else:
            m1, m2 = bilby.gw.conversion.total_mass_and_mass_ratio_to_component_masses(np.array(pos_event["mass_ratio"]), np.array(pos_event["total_mass_source"]))

        pos_event['lambda_tilde'], lamT_weights = lambdas_from_eos(eos_dir, eos_prob, num_eos, m1, m2, iterator=iterator)

    else:
        if "lambda_tilde" not in data_keys:
            if "lambda_1" in data_keys and "lambda_2" in data_keys:
                if "mass_1_source" in data_keys and "mass_2_source" in data_keys:
                    m1 = pos_event["mass_1_source"]
                    m2 = pos_event["mass_2_source"]
                elif "mass_ratio" in data_keys and "total_mass_source" in data_keys:
                    m1, m2 = bilby.gw.conversion.total_mass_and_mass_ratio_to_component_masses(1./np.array(pos_event["mass_ratio"]), np.array(pos_event["total_mass_source"]))

                pos_event["lambda_tilde"] = bilby.gw.conversion.lambda_1_lambda_2_to_lambda_tilde(pos_event["lambda_1"], pos_event["lambda_2"], m1, m2)
            else:
                raise ValueError("EoS marginalization disabled but no tidal information available: provide tidal deformability posteriors or set pos_marginalization=Trueto marginalize over a set of EoS")
    
    data_pos = {'Mtot':pos_event['total_mass_source'], 'LambdaTilde': pos_event['lambda_tilde'], 'ChiEff':pos_event['chi_eff'], 'Mratio_fixed':(1./np.array(pos_event['mass_ratio'])).tolist()}
    

    return data_pos, lamT_weights


def compute_bns_remnant_probs(classifiers="A", analysis="pos", par_file=None, is_bilby_pos=True, pos_marginalization=False, eosweights=None, eosdir=None, count='all', lamweight=None, iterator=tqdm):

    """
    Runs ClassifierA and/or ClassifierB to predict the remnant of a BNS merger,
    either from posterior samples or from a low-latency point estimate.

    Args:
        classifiers (str): which classifier(s) to run - any combination of
          "A" and "B" (e.g. "A", "B", "AB") (default "A").
        analysis (str): "pos" to analyse posterior samples, or "lowlat" to
          analyse a low-latency point estimate (default "pos").
        par_file (str or dict): path to the input file - a posterior-samples
          JSON for analysis="pos", or a low-latency point-estimate JSON for
          analysis="lowlat". For analysis="pos", this can also be an
          already-loaded dict of posterior samples in which case is_bilby_pos is ignored.
        is_bilby_pos (bool): if True (default), it assumes that the supplied posterior
          file is the result of a bilby run, it is loaded via the bilby read_in_result
          function, otherwise as a standard `.json` file.
        pos_marginalization (bool): for analysis="pos" only - if True,
          lambda_tilde is marginalized over a set of EoS instead of being
          read directly from par_file (default False).
        eosweights (str, optional): path to the EoS posterior-probability
          file. If not provided, falls back to the bundled default
          (eos_pos_setA.txt).
        eosdir (str, optional): path to the directory of EoS files. If not
          provided, falls back to the bundled default (MRL_default).
        count (int or 'all'): number of EoS to marginalize over, passed
          through to the EoS marginalization functions (default 'all', i.e.
          every EoS available in eosdir).
        lamweight (str, optional): determines the EoS marginalization procedure, "lambda" to 
          weight lambda_tilde by EoS probability before classification, or
          "prediction" to classify per-EoS and weight the resulting probabilities.
        iterator: allows to pass custom iterators (default tqdm)

    Returns:
        dict with keys 'Probs_Classifier_A' and 'Probs_Classifier_B', each
          mapping to a dict of named probabilities:

          'Probs_Classifier_A' (dict):
              'Prompt_Collapse': probability of prompt collapse to black hole
              'NS_Remnant': probability of neutron star remnant
              (both None if "A" not in classifiers)

          'Probs_Classifier_B' (dict):
              'Prompt_Collapse': probability of prompt collapse to black hole
              'HMNS': probability of forming a hypermassive neutron star
              'Long_Lived_NS': probability of forming a long-lived neutron star
              (all None if "B" not in classifiers)

    Raises:
        ValueError if ANALYSIS is not "pos" or "lowlat", if LAMWEIGHT is
          invalid for analysis="lowlat", if POS_MARGINALIZATION is True for
          posterior analyses but LAMWEIGHT is not specified.
    """
    logger.info(f"Running classifier {classifiers}")

    scaler_A, model_A, scaler_B, model_B = load_classifier_models()

    probs_remn_a = {}
    probs_remn_b = {}

    if analysis == 'lowlat':

        logger.info("Running on LOW-LATENCY data")
        logger.info(f"EOS marginalization weighting over {lamweight}")

        if not eosdir:
            eosdir = str(DEFAULT_EOS_DIR)
            logger.warning("No EoS data provided, reverting to default 'MRL_default'")
        if not eosweights:
            eosweights = str(DEFAULT_EOS_PROB)
            logger.warning("No EoS posteriors file provided, reverting to default 'eos_pos_setA.txt'")

        if lamweight != 'lambda' and lamweight != 'prediction':
            raise ValueError(f'lamweight "{lamweight}" is not a valid entry. Options are "lambda" to weight lambda tilde or "prediction" to weight the classifier predictions')

        total_mass, mass_ratio, effective_spin, lamT_and_weights = compute_low_lat_params(par_file, eosdir, eosweights, count, iterator=iterator)

        if lamweight == "lambda":

            lamT_wmean = np.average(lamT_and_weights[:,0], weights=lamT_and_weights[:,1])

            data_lowlat = {'Mtot':[total_mass], 'LambdaTilde': [lamT_wmean], 'ChiEff':[effective_spin], 'Mratio_fixed':[mass_ratio]}
            data_x = pd.DataFrame(data_lowlat)

            if "A" in classifiers:

                probs = run_classifierA_analysis(data_x, scaler_A, model_A, probs=True)[0]
                prob_pca = probs[1]
                prob_ns = probs[0]

                probs_remn_a["Prompt_Collapse"] = prob_pca
                probs_remn_a["NS_Remnant"] = prob_ns

            else:
                probs_remn_a["Prompt_Collapse"] = None
                probs_remn_a["NS_Remnant"] = None

            if "B" in classifiers:

                probs = run_classifierB_analysis(data_x, scaler_B, model_B, probs=True)[0]
                prob_pcb = probs[0]
                prob_hmns = probs[1]
                prob_long = probs[2]

                probs_remn_b["Prompt_Collapse"] = prob_pcb
                probs_remn_b["HMNS"] = prob_hmns
                probs_remn_b["Long_Lived_NS"] = prob_long

            else:
                probs_remn_b["Prompt_Collapse"] = None
                probs_remn_b["HMNS"] = None
                probs_remn_b["Long_Lived_NS"] = None


        elif lamweight == 'prediction':

            N = len(lamT_and_weights[:,0])
            mtot = [total_mass] *(N)
            chieff = [effective_spin] * (N)
            mratio = [mass_ratio] * (N)
           

            data_lowlat = {'Mtot':mtot, 'LambdaTilde': lamT_and_weights[:,0], 'ChiEff':chieff, 'Mratio_fixed':mratio}
            data_x = pd.DataFrame(data_lowlat)

            if "A" in classifiers:

                probs = run_classifierA_analysis(data_x, scaler_A, model_A, probs=True)
                
                prob_ns = np.average(probs[:,0], weights=lamT_and_weights[:,1])
                prob_pca = np.average(probs[:,1], weights=lamT_and_weights[:,1])
                
                probs_remn_a["Prompt_Collapse"] = prob_pca
                probs_remn_a["NS_Remnant"] = prob_ns

            else:
                probs_remn_a["Prompt_Collapse"] = None
                probs_remn_a["NS_Remnant"] = None

            if "B" in classifiers:

                probs = run_classifierB_analysis(data_x, scaler_B, model_B, probs=True)

                prob_pcb = np.average(probs[:,0], weights=lamT_and_weights[:,1])
                prob_hmns = np.average(probs[:,1], weights=lamT_and_weights[:,1])
                prob_long = np.average(probs[:,2], weights=lamT_and_weights[:,1])

                probs_remn_b["Prompt_Collapse"] = prob_pcb
                probs_remn_b["HMNS"] = prob_hmns
                probs_remn_b["Long_Lived_NS"] = prob_long

            else:
                probs_remn_b["Prompt_Collapse"] = None
                probs_remn_b["HMNS"] = None
                probs_remn_b["Long_Lived_NS"] = None

    elif analysis == 'pos':

        logger.info("Running on POSTERIORS data")
        
        if pos_marginalization and lamweight=='prediction':
            if not eosdir:
                eosdir = str(DEFAULT_EOS_DIR)
                logger.warning("EoS marginalization requested but no EoS data provided, reverting to default 'MRL_default'")
            if not eosweights:
                eosweights = str(DEFAULT_EOS_PROB)
                logger.warning("EoS marginalization requested but no EoS posteriors file provided, reverting to default 'eos_pos_setA.txt'")

            pos, lamT_and_weights = prepare_pos_data(par_file, is_bilby_pos, eosdir, eosweights, count, compute_lambdas=True, iterator=iterator)

            sum_a = np.zeros(2)
            sum_b = np.zeros(3)
            n_samples = len(pos['Mtot'])

            for mm in iterator(range(n_samples)):
                
                N = len(lamT_and_weights[:,mm,0])
                lamT = lamT_and_weights[:,mm, 0]
                mtot = [pos['Mtot'][mm]] *(N)
                chieff = [pos['ChiEff'][mm]] * (N)
                mratio = [pos['Mratio_fixed'][mm]] * (N)

                data_tmp = {'Mtot':mtot, 'LambdaTilde': lamT, 'ChiEff':chieff, 'Mratio_fixed':mratio}
                data_x = pd.DataFrame(data_tmp)

                if "A" in classifiers:

                    probs = run_classifierA_analysis(data_x, scaler_A, model_A, probs=True)
                
                    prob_ns = np.average(probs[:,0], weights=lamT_and_weights[:,mm,1])
                    prob_pca = np.average(probs[:,1], weights=lamT_and_weights[:,mm,1])
                   
                    sum_a += [prob_pca, prob_ns]

                if "B" in classifiers:

                    probs = run_classifierB_analysis(data_x, scaler_B, model_B, probs=True)

                    prob_pcb = np.average(probs[:,0], weights=lamT_and_weights[:,mm,1])
                    prob_hmns = np.average(probs[:,1], weights=lamT_and_weights[:,mm,1])
                    prob_long = np.average(probs[:,2], weights=lamT_and_weights[:,mm,1])
                    
                    sum_b += [prob_pcb, prob_hmns, prob_long]

            probs_remn_a["Prompt_Collapse"] = (sum_a / n_samples).tolist()[0] if "A" in classifiers else None
            probs_remn_a["NS_Remnant"] = (sum_a / n_samples).tolist()[1] if "A" in classifiers else None
            
            probs_remn_b["Prompt_Collapse"] = (sum_b / n_samples).tolist()[0] if "B" in classifiers else None
            probs_remn_b["HMNS"] = (sum_b / n_samples).tolist()[1] if "B" in classifiers else None
            probs_remn_b["Long_Lived_NS"] = (sum_b / n_samples).tolist()[2] if "B" in classifiers else None

        
        else:

            if pos_marginalization and lamweight=='lambda':

                if not eosdir:
                    eosdir = str(DEFAULT_EOS_DIR)
                    logger.warning("EoS marginalization requested but no EoS data provided, reverting to default 'MRL_default'")
                if not eosweights:
                    eosweights = str(DEFAULT_EOS_PROB)
                    logger.warning("EoS marginalization requested but no EoS posteriors file provided, reverting to default 'eos_pos_setA.txt'")
       
                pos_event, _ = prepare_pos_data(par_file, is_bilby_pos, eosdir, eosweights, count, compute_lambdas=True, iterator=iterator)

        
            elif not pos_marginalization:
                pos_event, _ = prepare_pos_data(par_file, is_bilby_pos, iterator=iterator)

            else:
                raise ValueError('Invalid combination of marginalization arguments')

            data_x = pd.DataFrame(pos_event)

            if "A" in classifiers:

                prob_pca, prob_ns = run_classifierA_analysis(data_x, scaler_A, model_A)
                probs_remn_a["Prompt_Collapse"] = prob_pca
                probs_remn_a["NS_Remnant"] = prob_ns
            else:
                probs_remn_a["Prompt_Collapse"] = None
                probs_remn_a["NS_Remnant"] = None

            if "B" in classifiers:

                prob_pcb, prob_hmns, prob_long = run_classifierB_analysis(data_x, scaler_B, model_B)
                probs_remn_b["Prompt_Collapse"] = prob_pcb
                probs_remn_b["HMNS"] = prob_hmns
                probs_remn_b["Long_Lived_NS"] = prob_long
            else:
                probs_remn_b["Prompt_Collapse"] = None
                probs_remn_b["HMNS"] = None
                probs_remn_b["Long_Lived_NS"] = None

    else:
        raise ValueError(f'Analysis "{analysis}" is not a valid entry. Options are "pos" for posteriors and "lowlat" for low-latency')


    return {"Probs_Classifier_A":probs_remn_a, "Probs_Classifier_B":probs_remn_b}


