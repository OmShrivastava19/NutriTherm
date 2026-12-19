Ranking reversals in vegetable nutrient concentration and true retention: mass balance and exploratory machine learning
Journal of Food Measurement and Characterization
Om Shrivastava and Nilamadhab Mishra
School of Computing Science Engineering and Artificial Intelligence, VIT Bhopal University, Kothrikalan, Sehore 466114, Madhya Pradesh, India
nilamadhab.mishra@vitbhopal.ac.in

Online Resource 2
Run python analyse.py from an extracted writable folder after installing requirements.txt. The script overwrites derived CSVs and all four plots. To capture the summary use python analyse.py > results.txt.

Inputs: Lee.csv (archived) and source.csv (index extraction including Duncan letters), [16] Tables 2 and 3. ND = not determined. Columns C, K, alpha, beta are vitamin C, vitamin K, alpha-tocopherol and beta-carotene, mg/kg. _TR = percent retention. wu.csv [17] Tables 2,4. folate.csv [18] Table 1. minerals.csv [19] Tables 6–13 (dry matter). solar.csv [22] Table 3 (archived ratios checked against recomputed values). For Wu, analyte IDs follow table order. Reported standard deviations are not used for inference.

Outputs: endpoints and compatibility reproduce the yield checks. pairs lists first minus second treatment. leaders includes gaps only for unique maxima. separated uses C or T or both for disjoint superscripts. A dash means not assessed. screen gives jointly separated reversals. thresholds gives break-even ratios, scenario bounds and solar grams for 80 g comparator. Figures 1–4 supplied as PNG, EPS and vector PDF. minerals.csv also records concentration letter sets and mineral_screen.csv lists all reversed pairs. spinach.csv transcribes [21], Tables 2–6 (mass g, concentrations mg/100 g, retention %). spinach_check.csv gives conditional calculations. sensitivity.csv is the yield screen. dietz.csv [20], Table 2, carotene mg/100 g fresh weight. Raw retention is 100 by definition. search_log.csv contains the additional search. Source tables are cited below. No participant or unpublished trial data are included.

[1] E.W. Murphy, P.E. Criner, B.C. Gray, J. Agric. Food Chem. 23, 1153-1157 (1975). https://doi.org/10.1021/jf60202a021
[2] M. Palermo, N. Pellegrini, V. Fogliano, J. Sci. Food Agric. 94, 1057-1070 (2014). https://doi.org/10.1002/jsfa.6478
[3] A. Bognár, J. Piekarski, J. Food Compos. Anal. 13, 391–410 (2000). https://doi.org/10.1006/jfca.2000.0922
[4] US Department of Agriculture, Agricultural Research Service, USDA Table of Nutrient Retention Factors, Release 6 (2007). https://www.ars.usda.gov/ARSUserFiles/80400530/pdf/retn06.pdf
[5] A.D.T. Fabbri, G.A. Crosby, Int. J. Gastron. Food Sci. 3, 2–11 (2016). https://doi.org/10.1016/j.ijgfs.2015.11.001
[6] E. Lešková, J. Kubíková, E. Kováčiková, M. Košická, J. Porubská, K. Holčíková, J. Food Compos. Anal. 19, 252–276 (2006). https://doi.org/10.1016/j.jfca.2005.04.014
[7] S.L. Huey, E.M. Konieczynski, N.H. Mehta, J.T. Krisher, A. Bhargava, V.M. Friesen, M.N.N. Mbuya, E.C. Monterrosa, A.M. Nyangaresi, S. Mehta, Nat. Food 4, 978–985 (2023). https://doi.org/10.1038/s43016-023-00874-y
[8] C. Miglio, E. Chiavaro, A. Visconti, V. Fogliano, N. Pellegrini, J. Agric. Food Chem. 56, 139–147 (2008). https://doi.org/10.1021/jf072304b
[9] A. Razzak, T. Mahjabin, M.R.M. Khan, M. Hossain, U. Sadia, W. Zzaman, Heliyon 9, e21709 (2023). https://doi.org/10.1016/j.heliyon.2023.e21709
[10] S. Bernhardt, E. Schlich, J. Food Eng. 77, 327–333 (2006). https://doi.org/10.1016/j.jfoodeng.2005.06.040
[11] S. Bureau, S. Mouhoubi, L. Touloumet, C. Garcia, F. Moreau, V. Bédouet, C.M.G.C. Renard, LWT 64, 735–741 (2015). https://doi.org/10.1016/j.lwt.2015.06.016
[12] X. Zhong, K.D. Dolan, E. Almenar, Innov. Food Sci. Emerg. Technol. 31, 116–122 (2015). https://doi.org/10.1016/j.ifset.2015.07.002
[13] A. Fratianni, A. D’Agostino, S. Niro, A. Bufano, B. Paura, G. Panfili, Foods 10, 960 (2021). https://doi.org/10.3390/foods10050960
[14] A. Nartea, B. Fanesi, P.M. Falcone, D. Pacetti, N.G. Frega, Foods 10, 196 (2021). https://doi.org/10.3390/foods10020196
[15] A. Fratianni, D. Albanese, G. Ianiri, C. Vitone, F. Malvano, P. Avino, G. Panfili, Foods 13, 472 (2024). https://doi.org/10.3390/foods13030472
[16] S. Lee, Y. Choi, H.S. Jeong, J. Lee, J. Sung, Food Sci. Biotechnol. 27, 333-342 (2018). https://doi.org/10.1007/s10068-017-0281-1
[17] X. Wu, Y. Zhao, D.B. Haytowitz, P. Chen, P.R. Pehrsson, Heliyon 5, e01310 (2019). https://doi.org/10.1016/j.heliyon.2019.e01310
[18] C.M. Della Lucia, E.R. Da Silva Mota, T.A. Montini, S.M.R. Ribeiro, J.B.P. Chaves, H.M. Pinheiro-Sant’Ana, Arch. Latinoam. Nutr. 64, 59-68 (2014). https://doi.org/10.37527/2014.64.1.008
[19] S. Lisciani, A. Aguzzi, P. Gabrielli, E. Camilli, L. Gambelli, L. Marletta, S. Marconi, Nutrients 17, 423 (2025). https://doi.org/10.3390/nu17030423
[20] J.M. Dietz, S. Sri Kantha, J.W. Erdman Jr., Plant Foods Hum. Nutr. 38, 333–341 (1988). https://doi.org/10.1007/BF01091731
[21] B. Semercioğlu, Y. Beyhan, Int. J. Food Sci. Technol. 61, vvag251 (2026). https://doi.org/10.1093/ijfood/vvag251
[22] N.R. Dave, B.M. Vaid, Asian J. Home Sci. 5, 193–196 (2010). https://researchjournal.co.in/upload/assignments/5_193-196.pdf
[23] M.G. Kendall, Biometrika 33, 239–251 (1945). https://doi.org/10.1093/biomet/33.3.239
[24] D.B. Duncan, Biometrics 11, 1–42 (1955). https://doi.org/10.2307/3001478
[25] H.P. Piepho, Agron. J. 110, 431–434 (2018). https://doi.org/10.2134/agronj2017.10.0580
[26] C.A. Field, A.H. Welsh, J. R. Stat. Soc. B 69, 369–390 (2007). https://doi.org/10.1111/j.1467-9868.2007.00593.x
[27] S.H. Hurlbert, Ecol. Monogr. 54, 187–211 (1984). https://doi.org/10.2307/1942661
[28] S.L.R. Ellison, A. Williams (eds.), Quantifying Uncertainty in Analytical Measurement, 3rd edn. (Eurachem/CITAC, 2012). ISBN 978-0-948926-30-3
[29] P.J. van Jaarsveld, D.W. Marais, E. Harmse, P. Nestel, D.B. Rodriguez-Amaya, J. Food Compos. Anal. 19, 321–329 (2006). https://doi.org/10.1016/j.jfca.2004.10.007
[30] F.F. De Moura, A. Miloff, E. Boy, Crit. Rev. Food Sci. Nutr. 55, 1246–1269 (2015). https://doi.org/10.1080/10408398.2012.724477
[31] S. Buratti, C. Cappa, S. Benedetti, G. Giovanelli, Foods 9, 607 (2020). https://doi.org/10.3390/foods9050607
[32] C.A.B. Marinuci, I.M.P. Narita, E. Nascimento et al., J. Food Meas. Charact. 20, 17864–17879 (2026). https://doi.org/10.1007/s11694-026-04806-9
[33] A. Bengtsson, M. Larsson Alminger, U. Svanberg, J. Agric. Food Chem. 57, 9693–9698 (2009). https://doi.org/10.1021/jf901692r
[34] N.T. de Castro, E.R. de Alencar, R.P. Zandonadi, H. Han, A. Raposo, A. Ariza-Montes, L. Araya-Castillo, R.B.A. Botelho, Foods 10, 1782 (2021). https://doi.org/10.3390/foods10081782
[35] N.K. Subramanian, P.J. White, M.R. Broadley, G. Ramsay, Ann. Bot. 107, 681–691 (2011). https://doi.org/10.1093/aob/mcr009
[36] J. Lachman, K. Hamouz, J. Musilová, K. Hejtmánková, Z. Kotíková, K. Pazderů, K. Domkářová, V. Pivec, J. Cimr, Food Chem. 138, 1189–1197 (2013). https://doi.org/10.1016/j.foodchem.2012.11.114
[37] M. Czarnowska-Kujawska, A. Draszanowska, M. Chróst, M. Starowicz, Appl. Sci. 13, 4086 (2023). https://doi.org/10.3390/app13074086
[38] I. Douiri-Bedoui, H. Abdellaoui, R. Alexa, P. Jacolot, C. Druon, F.J. Tessier, J.C. Laguerre, Procedia Food Sci. 1, 805–813 (2011). https://doi.org/10.1016/j.profoo.2011.09.122
[39] S. Mandliya, J. Majumdar, S. Misra et al., J. Food Meas. Charact. 17, 2881–2891 (2023). https://doi.org/10.1007/s11694-023-01833-8
[40] S. Kumar, B. Aalbersberg, J. Food Compos. Anal. 19, 311–320 (2006). https://doi.org/10.1016/j.jfca.2005.06.007

MACHINE LEARNING EXTENSION
Run python ml_analysis.py > ml_results.txt from this folder. The models are exploratory and never use reconstructed cooking yield or any retention-derived feature. The outcome is a reversal of printed concentration and true-retention ranks. See ml_analysis.py for exact preprocessing, fixed hyperparameters and grouping.
Inputs: Lee.csv, dietz.csv, wu.csv, folate.csv, minerals.csv, spinach.csv. Lee treatment durations transcribed from Table 1 [16] (table conflicts with prose; sensitivity only). Lisciani duration and fresh-mass yield from Table 1 [19] are independent process measurements; dry-matter mass is not inferred from target retention.
Outputs: lee_duration.csv, mineral_independent_metadata.csv, ml_pair_features_and_labels.csv, ml_predictions.csv, ml_fold_metrics.csv, ml_metrics.csv, ml_mass_balance_diagnostic.csv, ml_results.txt. The audit table contains retention values for verifying the labels only. Do not train on them. The external studies were excluded from Lee fitting; Dietz beta-carotene has one reversal across four pairs. Single-class external sets cannot support AUROC, AP or balanced accuracy. The spinach conditional benchmark is not independent validation because the concentration basis is ambiguous.
[41] D.R. Roberts et al., Ecography 40, 913–929 (2017). https://doi.org/10.1111/ecog.02881
[42] T. Saito, M. Rehmsmeier, PLoS ONE 10, e0118432 (2015). https://doi.org/10.1371/journal.pone.0118432

R3 REPRODUCTION
Install requirements.txt in a clean Python environment, then run:
python analyse.py > results.txt
python compare.py > comparison.log
The second command imports ml_analysis.py and regenerates labels, earlier classifiers and external checks. Its first 25 output lines reproduce ml_results.txt. The newly added models are internal comparisons only. Mineral K is explicitly recoded as potassium in modelling to prevent an external category collision with vitamin K.
comparison.csv = pooled Table 4. folds.csv = individual held-out vegetables. held_out.csv = predictions, labels, fold-specific thresholds. threshold_by_fold.csv = inner-loop choices. ranges.csv = central 95% resampling ranges and paired differences. bootstrap_weights.csv = multiplicities of each vegetable by draw. ties.csv = excluded source pairs. The 10 clusters represent vegetables within a single source study. Never use label columns or retention-derived variables for prediction.
Always = agreement. Gap = contrast-only logistic. LR = full logistic. RF = random forest. Extra = extremely randomised trees. Boost = gradient boosting. SVM = radial basis support vector machine. Vote = five-model mean. Nested = mean of Gap and Boost with accuracy-selected threshold in nine inner vegetable folds. Training weights are balanced. No external test was used for selection.
