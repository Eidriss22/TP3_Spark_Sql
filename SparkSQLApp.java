package ma.enset;

import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;

import static org.apache.spark.sql.functions.*;

/**
 * TP Spark SQL - Bike Sharing Analysis
 *
 * Dataset columns:
 *   rental_id, user_id, age, gender, start_time, end_time,
 *   start_station, end_station, duration_minutes, price
 *
 * Built for Spark 4.1.1 (Scala 2.13) on Java 17+.
 *
 * Run notes:
 *  - JVM must be Java 17+ with --add-opens flags (see pom.xml / README).
 *  - The CSV path can be passed as args[0]; defaults to "rentals (1).csv".
 */
public class SparkSQLApp {

    public static void main(String[] args) {

        // CSV path is parameterized so the app runs from the IDE or the CLI.
        // The default keeps the original filename with the literal space.
        String csvPath = (args.length > 0) ? args[0] : "rentals (1).csv";

        SparkSession spark = SparkSession.builder()
                .appName("TP-SparkSQL-BikeSharing")
                .master("local[*]")
                // Fix the session time zone so timestamp parsing is reproducible
                // across machines (avoids local-TZ drift on start_time/end_time).
                .config("spark.sql.session.timeZone", "UTC")
                // Hint Spark to use fewer shuffle partitions on a local dataset.
                // The default 200 is wasteful for a 5000-row CSV.
                .config("spark.sql.shuffle.partitions", "8")
                .getOrCreate();

        // Reduce log noise so the TP output is readable.
        spark.sparkContext().setLogLevel("WARN");

        try {
            // =====================================================================
            // PART 1 - Data Loading & Exploration
            // =====================================================================

            // Q1.1 - Load the CSV into a DataFrame.
            //  - header=true   : first row is the header
            //  - inferSchema   : let Spark detect int/double/timestamp types
            //  - timestampFmt  : explicit format matches "2025-01-23 19:35:00"
            System.out.println("\n========== Q1.1 - Load CSV ==========");
            Dataset<Row> rentals = spark.read()
                    .option("header", "true")
                    .option("inferSchema", "true")
                    .option("timestampFormat", "yyyy-MM-dd HH:mm:ss")
                    .csv(csvPath);

            // Note: we intentionally do NOT call .na().drop() globally.
            // Dropping every row with any null silently distorts every aggregation.
            // The dataset is clean for this TP, but in production you would scope
            // null-handling per column, e.g.:
            //   rentals = rentals.na().drop("any", new String[]{"rental_id","start_time"});

            // Q1.2 - Print the schema. Confirms timestamps were parsed correctly.
            System.out.println("\n========== Q1.2 - Schema ==========");
            rentals.printSchema();

            // Q1.3 - First 5 rows.
            System.out.println("\n========== Q1.3 - First 5 rows ==========");
            rentals.show(5, false);

            // Q1.4 - Total number of rentals in the dataset.
            System.out.println("\n========== Q1.4 - Total rentals ==========");
            long totalRentals = rentals.count();
            System.out.println("Total rentals: " + totalRentals);


            // =====================================================================
            // PART 2 - Create a Temporary View
            // =====================================================================
            // Q2 - Register the DataFrame as the SQL view name requested by the TP.
            //  - createOrReplaceTempView is safer than createTempView on re-runs
            //    (the latter throws if the view already exists in the session).
            System.out.println("\n========== Q2 - Temp view: bike_rentals_view ==========");
            rentals.createOrReplaceTempView("bike_rentals_view");
            spark.sql("SHOW TABLES").show(false);


            // =====================================================================
            // PART 3 - Basic SQL Queries
            // =====================================================================

            // Q3.1 - Rentals longer than 30 minutes.
            // Shown twice: once with the DataFrame API and once with raw SQL so
            // students see both styles. Both produce the same Catalyst plan.
            System.out.println("\n========== Q3.1 - Rentals > 30 minutes (DataFrame API) ==========");
            rentals.filter(col("duration_minutes").gt(30)).show(5, false);

            System.out.println("\n========== Q3.1 - Rentals > 30 minutes (Spark SQL) ==========");
            spark.sql(
                    "SELECT rental_id, user_id, start_station, duration_minutes " +
                    "FROM bike_rentals_view " +
                    "WHERE duration_minutes > 30"
            ).show(5, false);

            // Q3.2 - Rentals starting at "Station A".
            // IMPORTANT: the TP literally says "Station A", but no row in the dataset
            // starts at exactly "Station A" (stations are named like "Station Marina",
            // "Station Centre-Ville", etc.). We keep the literal query (returns 0
            // rows: that is the correct, faithful answer to the asked question) and
            // then demonstrate the same query against a real station so the output
            // is pedagogically useful.
            System.out.println("\n========== Q3.2 - start_station = 'Station A' (literal) ==========");
            spark.sql(
                    "SELECT * FROM bike_rentals_view WHERE start_station = 'Station A'"
            ).show(5, false);

            System.out.println("\n========== Q3.2 (bis) - start_station = 'Station Centre-Ville' ==========");
            spark.sql(
                    "SELECT rental_id, user_id, start_station, end_station, duration_minutes " +
                    "FROM bike_rentals_view WHERE start_station = 'Station Centre-Ville'"
            ).show(5, false);

            // Q3.3 - Total revenue (sum of price).
            System.out.println("\n========== Q3.3 - Total revenue ==========");
            spark.sql(
                    "SELECT ROUND(SUM(price), 2) AS total_revenue FROM bike_rentals_view"
            ).show(false);


            // =====================================================================
            // PART 4 - Aggregation Queries
            // =====================================================================

            // Q4.1 - Count rentals per start station, ordered desc for readability.
            System.out.println("\n========== Q4.1 - Rentals per start_station ==========");
            spark.sql(
                    "SELECT start_station, COUNT(*) AS nb_rentals " +
                    "FROM bike_rentals_view " +
                    "GROUP BY start_station " +
                    "ORDER BY nb_rentals DESC"
            ).show(false);

            // Q4.2 - Average rental duration per start station.
            System.out.println("\n========== Q4.2 - Average duration per start_station ==========");
            spark.sql(
                    "SELECT start_station, ROUND(AVG(duration_minutes), 2) AS avg_duration_min " +
                    "FROM bike_rentals_view " +
                    "GROUP BY start_station " +
                    "ORDER BY avg_duration_min DESC"
            ).show(false);

            // Q4.3 - Station with the highest number of rentals.
            // Using LIMIT 1 on the ordered count is the simplest and clearest way.
            // (An alternative is a window function: RANK() OVER (ORDER BY cnt DESC).)
            System.out.println("\n========== Q4.3 - Top start_station ==========");
            spark.sql(
                    "SELECT start_station, COUNT(*) AS nb_rentals " +
                    "FROM bike_rentals_view " +
                    "GROUP BY start_station " +
                    "ORDER BY nb_rentals DESC " +
                    "LIMIT 1"
            ).show(false);


            // =====================================================================
            // PART 5 - Time-Based Analysis
            // =====================================================================

            // Q5.1 - Extract the hour from start_time.
            // We use the DataFrame API here to showcase functions.hour(...).
            // The same can be done in SQL: HOUR(start_time).
            System.out.println("\n========== Q5.1 - Extract hour from start_time ==========");
            Dataset<Row> withHour = rentals.withColumn("start_hour", hour(col("start_time")));
            withHour.select("rental_id", "start_time", "start_hour").show(5, false);

            // Re-register a view that includes the new column for the queries below.
            withHour.createOrReplaceTempView("bike_rentals_h");

            // Q5.2 - Rentals per hour (peak hours).
            System.out.println("\n========== Q5.2 - Rentals per hour (peak hours) ==========");
            spark.sql(
                    "SELECT start_hour, COUNT(*) AS nb_rentals " +
                    "FROM bike_rentals_h " +
                    "GROUP BY start_hour " +
                    "ORDER BY nb_rentals DESC"
            ).show(24, false);

            // Q5.3 - Most popular start station during the morning (7-12, inclusive
            // on both ends as is the common reading of "7 to 12" in French TPs).
            System.out.println("\n========== Q5.3 - Top morning station (hours 7-12) ==========");
            spark.sql(
                    "SELECT start_station, COUNT(*) AS nb_rentals " +
                    "FROM bike_rentals_h " +
                    "WHERE start_hour BETWEEN 7 AND 12 " +
                    "GROUP BY start_station " +
                    "ORDER BY nb_rentals DESC " +
                    "LIMIT 1"
            ).show(false);


            // =====================================================================
            // PART 6 - User Behavior Analysis
            // =====================================================================

            // Q6.1 - Average age of users.
            // We use DISTINCT user_id so a user who rented many times is counted
            // once. If the question means "average age across rentals" (heavy users
            // weighted more), drop the DISTINCT - both readings are common, so we
            // show both for clarity.
            System.out.println("\n========== Q6.1 - Average age (per distinct user) ==========");
            spark.sql(
                    "SELECT ROUND(AVG(age), 2) AS avg_age_per_user " +
                    "FROM (SELECT DISTINCT user_id, age FROM bike_rentals_view)"
            ).show(false);

            System.out.println("\n========== Q6.1 (bis) - Average age (per rental row) ==========");
            spark.sql(
                    "SELECT ROUND(AVG(age), 2) AS avg_age_per_rental FROM bike_rentals_view"
            ).show(false);

            // Q6.2 - Count users by gender.
            // The dataset contains three values: M, F, and Autre (not only M/F as
            // the TP states). We group as-is rather than filter, so the real
            // distribution is visible.
            System.out.println("\n========== Q6.2 - Users by gender ==========");
            spark.sql(
                    "SELECT gender, COUNT(DISTINCT user_id) AS nb_users, " +
                    "       COUNT(*) AS nb_rentals " +
                    "FROM bike_rentals_view " +
                    "GROUP BY gender " +
                    "ORDER BY nb_rentals DESC"
            ).show(false);

            // Q6.3 - Which age group rents the most?
            // Buckets are built with CASE WHEN rather than integer division so each
            // band is explicit and easy to audit. We also report distinct users per
            // bucket alongside the rental count.
            System.out.println("\n========== Q6.3 - Age group with most rentals ==========");
            spark.sql(
                    "SELECT " +
                    "  CASE " +
                    "    WHEN age BETWEEN 18 AND 30 THEN '18-30' " +
                    "    WHEN age BETWEEN 31 AND 40 THEN '31-40' " +
                    "    WHEN age BETWEEN 41 AND 50 THEN '41-50' " +
                    "    WHEN age >= 51             THEN '51+' " +
                    "    ELSE 'under_18' " +
                    "  END AS age_group, " +
                    "  COUNT(*)                  AS nb_rentals, " +
                    "  COUNT(DISTINCT user_id)   AS nb_users " +
                    "FROM bike_rentals_view " +
                    "GROUP BY age_group " +
                    "ORDER BY nb_rentals DESC"
            ).show(false);

        } finally {
            // Always stop the session so the JVM exits cleanly. A leaked
            // SparkSession keeps the local cluster threads alive.
            spark.stop();
        }
    }
}
