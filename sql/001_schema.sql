BEGIN;

CREATE TABLE IF NOT EXISTS sample (
    sample_pk SERIAL PRIMARY KEY,
    sample_id TEXT NOT NULL UNIQUE,
    time_hours INTEGER NOT NULL CHECK (time_hours IN (1, 6, 24, 48)),
    replicate INTEGER NOT NULL,
    condition TEXT NOT NULL,
    group_label TEXT NOT NULL,
    lp_key TEXT NOT NULL UNIQUE,
    ln_key TEXT NOT NULL UNIQUE,
    mp_key TEXT NOT NULL UNIQUE,
    mn_key TEXT NOT NULL UNIQUE,
    p_key TEXT NOT NULL UNIQUE,
    t_key TEXT UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS preprocessing_run (
    preprocess_id SERIAL PRIMARY KEY,
    assay_type TEXT NOT NULL CHECK (assay_type IN ('LP', 'LN', 'MP', 'MN', 'P', 'T')),
    run_name TEXT NOT NULL,
    description TEXT,
    software_name TEXT,
    software_version TEXT,
    git_commit TEXT,
    parameter_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_by TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    is_release BOOLEAN NOT NULL DEFAULT FALSE,
    release_label TEXT,
    UNIQUE (assay_type, run_name)
);

CREATE TABLE IF NOT EXISTS lipid_feature (
    feature_id BIGSERIAL PRIMARY KEY,
    preprocess_id INTEGER NOT NULL REFERENCES preprocessing_run(preprocess_id) ON DELETE CASCADE,
    assay_type TEXT NOT NULL CHECK (assay_type IN ('LP', 'LN')),
    external_feature_id TEXT NOT NULL,
    feature_label TEXT NOT NULL,
    lipid_class TEXT,
    tentative_id TEXT,
    mz DOUBLE PRECISION,
    rt DOUBLE PRECISION,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (preprocess_id, external_feature_id)
);

CREATE TABLE IF NOT EXISTS lipid_abundance (
    sample_pk INTEGER NOT NULL REFERENCES sample(sample_pk) ON DELETE CASCADE,
    feature_id BIGINT NOT NULL REFERENCES lipid_feature(feature_id) ON DELETE CASCADE,
    abundance DOUBLE PRECISION,
    PRIMARY KEY (sample_pk, feature_id)
);

CREATE TABLE IF NOT EXISTS metabolite_feature (
    feature_id BIGSERIAL PRIMARY KEY,
    preprocess_id INTEGER NOT NULL REFERENCES preprocessing_run(preprocess_id) ON DELETE CASCADE,
    assay_type TEXT NOT NULL CHECK (assay_type IN ('MP', 'MN')),
    external_feature_id TEXT NOT NULL,
    feature_label TEXT NOT NULL,
    tentative_id TEXT,
    mz DOUBLE PRECISION,
    rt DOUBLE PRECISION,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (preprocess_id, external_feature_id)
);

CREATE TABLE IF NOT EXISTS metabolite_abundance (
    sample_pk INTEGER NOT NULL REFERENCES sample(sample_pk) ON DELETE CASCADE,
    feature_id BIGINT NOT NULL REFERENCES metabolite_feature(feature_id) ON DELETE CASCADE,
    abundance DOUBLE PRECISION,
    PRIMARY KEY (sample_pk, feature_id)
);

CREATE TABLE IF NOT EXISTS protein_feature (
    feature_id BIGSERIAL PRIMARY KEY,
    preprocess_id INTEGER NOT NULL REFERENCES preprocessing_run(preprocess_id) ON DELETE CASCADE,
    external_feature_id TEXT NOT NULL,
    feature_label TEXT NOT NULL,
    accession TEXT,
    gene_id TEXT,
    description TEXT,
    confidence_level TEXT,
    n_pep INTEGER,
    n_unique_pep INTEGER,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (preprocess_id, external_feature_id)
);

CREATE TABLE IF NOT EXISTS protein_abundance (
    sample_pk INTEGER NOT NULL REFERENCES sample(sample_pk) ON DELETE CASCADE,
    feature_id BIGINT NOT NULL REFERENCES protein_feature(feature_id) ON DELETE CASCADE,
    abundance DOUBLE PRECISION,
    PRIMARY KEY (sample_pk, feature_id)
);


CREATE TABLE IF NOT EXISTS transcript_feature (
    feature_id BIGSERIAL PRIMARY KEY,
    preprocess_id INTEGER NOT NULL REFERENCES preprocessing_run(preprocess_id) ON DELETE CASCADE,
    external_feature_id TEXT NOT NULL,
    gene_id TEXT NOT NULL,
    feature_label TEXT NOT NULL,
    chr TEXT,
    start_pos TEXT,
    end_pos TEXT,
    strand TEXT,
    length INTEGER,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (preprocess_id, external_feature_id)
);

CREATE TABLE IF NOT EXISTS transcript_counts (
    sample_pk INTEGER NOT NULL REFERENCES sample(sample_pk) ON DELETE CASCADE,
    feature_id BIGINT NOT NULL REFERENCES transcript_feature(feature_id) ON DELETE CASCADE,
    normalized_count DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (sample_pk, feature_id)
);

CREATE INDEX IF NOT EXISTS idx_sample_time_group ON sample(time_hours, group_label, replicate);
CREATE INDEX IF NOT EXISTS idx_preprocessing_run_assay ON preprocessing_run(assay_type, run_name);
CREATE INDEX IF NOT EXISTS idx_lipid_feature_preprocess ON lipid_feature(preprocess_id, assay_type);
CREATE INDEX IF NOT EXISTS idx_lipid_abundance_feature ON lipid_abundance(feature_id);
CREATE INDEX IF NOT EXISTS idx_lipid_abundance_sample ON lipid_abundance(sample_pk);
CREATE INDEX IF NOT EXISTS idx_metabolite_feature_preprocess ON metabolite_feature(preprocess_id, assay_type);
CREATE INDEX IF NOT EXISTS idx_metabolite_abundance_feature ON metabolite_abundance(feature_id);
CREATE INDEX IF NOT EXISTS idx_metabolite_abundance_sample ON metabolite_abundance(sample_pk);
CREATE INDEX IF NOT EXISTS idx_protein_feature_preprocess ON protein_feature(preprocess_id);
CREATE INDEX IF NOT EXISTS idx_protein_abundance_feature ON protein_abundance(feature_id);
CREATE INDEX IF NOT EXISTS idx_protein_abundance_sample ON protein_abundance(sample_pk);
CREATE INDEX IF NOT EXISTS idx_transcript_feature_preprocess ON transcript_feature(preprocess_id);
CREATE INDEX IF NOT EXISTS idx_transcript_counts_feature ON transcript_counts(feature_id);
CREATE INDEX IF NOT EXISTS idx_transcript_counts_sample ON transcript_counts(sample_pk);

COMMIT;
