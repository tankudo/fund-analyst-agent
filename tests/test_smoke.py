def test_spark_session_runs_a_job(spark):
    df = spark.createDataFrame([(1, "a"), (2, "b")], ["id", "text"])
    assert df.count() == 2
