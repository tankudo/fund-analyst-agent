"""One place to create the Spark session, so pipelines and tests use the same settings."""
from pyspark.sql import SparkSession


def get_spark(app_name: str = "fund-analyst-agent") -> SparkSession:
    """Local Spark session; small shuffle partitions because the data set is small."""
    return (
        SparkSession.builder.appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
