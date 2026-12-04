BEGIN;

CREATE OR REPLACE VIEW v_sample_manifest AS
SELECT
    sample_id,
    time_hours AS time,
    replicate,
    condition,
    group_label AS "group",
    lp_key AS "LP_key",
    ln_key AS "LN_key",
    mp_key AS "MP_key",
    mn_key AS "MN_key",
    p_key AS "P_key",
    t_key AS "T_key"
FROM sample;

CREATE OR REPLACE VIEW v_lp_long AS
SELECT
    pr.preprocess_id,
    pr.run_name,
    pr.release_label,
    lf.feature_id,
    lf.external_feature_id,
    lf.feature_label,
    lf.lipid_class,
    lf.tentative_id,
    lf.mz,
    lf.rt,
    s.sample_id,
    s.time_hours,
    s.replicate,
    s.condition,
    s.group_label,
    la.abundance
FROM lipid_abundance la
JOIN lipid_feature lf ON lf.feature_id = la.feature_id
JOIN preprocessing_run pr ON pr.preprocess_id = lf.preprocess_id
JOIN sample s ON s.sample_pk = la.sample_pk
WHERE lf.assay_type = 'LP';

CREATE OR REPLACE VIEW v_ln_long AS
SELECT
    pr.preprocess_id,
    pr.run_name,
    pr.release_label,
    lf.feature_id,
    lf.external_feature_id,
    lf.feature_label,
    lf.lipid_class,
    lf.tentative_id,
    lf.mz,
    lf.rt,
    s.sample_id,
    s.time_hours,
    s.replicate,
    s.condition,
    s.group_label,
    la.abundance
FROM lipid_abundance la
JOIN lipid_feature lf ON lf.feature_id = la.feature_id
JOIN preprocessing_run pr ON pr.preprocess_id = lf.preprocess_id
JOIN sample s ON s.sample_pk = la.sample_pk
WHERE lf.assay_type = 'LN';

CREATE OR REPLACE VIEW v_mp_long AS
SELECT
    pr.preprocess_id,
    pr.run_name,
    pr.release_label,
    mf.feature_id,
    mf.external_feature_id,
    mf.feature_label,
    mf.tentative_id,
    mf.mz,
    mf.rt,
    s.sample_id,
    s.time_hours,
    s.replicate,
    s.condition,
    s.group_label,
    ma.abundance
FROM metabolite_abundance ma
JOIN metabolite_feature mf ON mf.feature_id = ma.feature_id
JOIN preprocessing_run pr ON pr.preprocess_id = mf.preprocess_id
JOIN sample s ON s.sample_pk = ma.sample_pk
WHERE mf.assay_type = 'MP';

CREATE OR REPLACE VIEW v_mn_long AS
SELECT
    pr.preprocess_id,
    pr.run_name,
    pr.release_label,
    mf.feature_id,
    mf.external_feature_id,
    mf.feature_label,
    mf.tentative_id,
    mf.mz,
    mf.rt,
    s.sample_id,
    s.time_hours,
    s.replicate,
    s.condition,
    s.group_label,
    ma.abundance
FROM metabolite_abundance ma
JOIN metabolite_feature mf ON mf.feature_id = ma.feature_id
JOIN preprocessing_run pr ON pr.preprocess_id = mf.preprocess_id
JOIN sample s ON s.sample_pk = ma.sample_pk
WHERE mf.assay_type = 'MN';

CREATE OR REPLACE VIEW v_p_long AS
SELECT
    pr.preprocess_id,
    pr.run_name,
    pr.release_label,
    pf.feature_id,
    pf.external_feature_id,
    pf.feature_label,
    pf.accession,
    pf.gene_id,
    pf.description,
    pf.confidence_level,
    pf.n_pep,
    pf.n_unique_pep,
    s.sample_id,
    s.time_hours,
    s.replicate,
    s.condition,
    s.group_label,
    pa.abundance
FROM protein_abundance pa
JOIN protein_feature pf ON pf.feature_id = pa.feature_id
JOIN preprocessing_run pr ON pr.preprocess_id = pf.preprocess_id
JOIN sample s ON s.sample_pk = pa.sample_pk;


CREATE OR REPLACE VIEW v_t_long AS
SELECT
    pr.preprocess_id,
    pr.run_name,
    pr.release_label,
    tf.feature_id,
    tf.external_feature_id,
    tf.gene_id,
    tf.feature_label,
    tf.chr,
    tf.start_pos,
    tf.end_pos,
    tf.strand,
    tf.length,
    s.sample_id,
    s.time_hours,
    s.replicate,
    s.condition,
    s.group_label,
    tc.normalized_count AS abundance
FROM transcript_counts tc
JOIN transcript_feature tf ON tf.feature_id = tc.feature_id
JOIN preprocessing_run pr ON pr.preprocess_id = tf.preprocess_id
JOIN sample s ON s.sample_pk = tc.sample_pk;


COMMIT;
