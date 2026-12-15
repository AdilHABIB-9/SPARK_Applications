from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from graphframes import GraphFrame


def afficher_resultats_tournoi(graph: GraphFrame, tournament_name: str, year: int):
    """
    Question 3:
    Affiche les résultats (année du tournoi, round, round order, Winner, Loser, match_score)
    d'un tournoi passé en argument pour une année donnée en filtrant le graphe créé.
    """
    print(f"\n=== 3. Résultats du tournoi '{tournament_name}' ({year}) ===")

    # Filtrage du sous-graphe sur le nom et l'année du tournoi
    sub_edges = graph.edges.filter(
        (F.lower(F.col("tourn_name")) == tournament_name.lower()) &
        (F.col("tourn_start_year") == year)
    )
    sub_graph = GraphFrame(graph.vertices, sub_edges)

    # Utilisation des triplets (src = Winner, edge = Match, dst = Loser)
    results = (
        sub_graph.triplets
        .select(
            F.col("edge.tourn_start_year").alias("annee_tournoi"),
            F.col("edge.tourn_round").alias("round"),
            F.col("edge.tourn_round_order").cast("int").alias("round_order"),
            F.concat_ws(" ", F.col("src.first_name"), F.col("src.last_name")).alias("Winner"),
            F.concat_ws(" ", F.col("dst.first_name"), F.col("dst.last_name")).alias("Loser"),
            F.col("edge.match_score").alias("match_score"),
            F.col("edge.match_order").cast("int").alias("match_order")
        )
        .orderBy(F.col("round_order").asc(), F.col("match_order").asc())
        .drop("match_order")
    )
    results.show(100, truncate=False)
    return results


def main():
    spark = (
        SparkSession.builder
        .appName("SubProject 1.2 - ATP World Tour 2020-2022 (GraphFrames)")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    # Requis par GraphFrames pour connectedComponents()
    spark.sparkContext.setCheckpointDir("/tmp/spark-checkpoints-atp")

    data_dir = "/workspace/subproject-1.2-atp-2020-2022-graphframes/data"

    # =========================================================================
    # 1. Créer les DataFrames des Joueurs et des Matches
    #    - Sélectionner les colonnes importantes
    #    - Renommer winner_id -> src et loser_id -> dst
    #    - Convertir tourn_start_date et birthdate au format yyyy-MM-dd
    # =========================================================================
    print("\n=== 1. Préparation des DataFrames Joueurs (Vertices) et Matches (Edges) ===")

    raw_players = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(f"{data_dir}/player_overviews.csv")
    )

    players_df = (
        raw_players
        .select(
            F.col("player_id").alias("id"),
            F.col("first_name"),
            F.col("last_name"),
            F.col("flag_code"),
            F.to_date(F.col("birthdate"), "yyyy.MM.dd").alias("birthdate"),
            F.col("handedness"),
            F.col("height_cm")
        )
        .filter(F.col("id").isNotNull())
        .dropDuplicates(["id"])
        .cache()
    )

    raw_matches = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(f"{data_dir}/match_scores_2020-2022.csv")
    )

    matches_df = (
        raw_matches
        .select(
            F.col("winner_id").alias("src"),
            F.col("loser_id").alias("dst"),
            F.col("match_id"),
            F.col("tourn_id"),
            F.col("tourn_name"),
            F.col("tourn_place"),
            F.to_date(F.col("tourn_start_date"), "yyyy.MM.dd").alias("tourn_start_date"),
            F.col("tourn_start_year").cast("int").alias("tourn_start_year"),
            F.col("tourn_round"),
            F.col("tourn_round_order").cast("int").alias("tourn_round_order"),
            F.col("match_order").cast("int").alias("match_order"),
            F.col("match_score"),
            F.col("winner_sets"),
            F.col("loser_sets")
        )
        .filter(F.col("src").isNotNull() & F.col("dst").isNotNull())
        .cache()
    )

    print("Schéma Joueurs (vertices) :")
    players_df.printSchema()
    players_df.show(5, truncate=False)

    print("Schéma Matches (edges) :")
    matches_df.printSchema()
    matches_df.show(5, truncate=False)

    # =========================================================================
    # 2. Créer le graphe représentant l'ensemble des matches ATP (2020-2022)
    # =========================================================================
    print("\n=== 2. Création du GraphFrame global (2020-2022) ===")
    atp_graph = GraphFrame(players_df, matches_df)
    print(f"Nombre total de sommets (joueurs) : {atp_graph.vertices.count()}")
    print(f"Nombre total d'arêtes (matchs)   : {atp_graph.edges.count()}")

    # =========================================================================
    # 3. Fonction d'affichage des résultats d'un tournoi pour une année donnée
    # =========================================================================
    afficher_resultats_tournoi(atp_graph, "nitto-atp-finals", 2020)

    # =========================================================================
    # 4. Sous-graphe pour 'nitto-atp-finals' en 2020
    # =========================================================================
    print("\n=== 4. Sous-graphe 'nitto-atp-finals' (2020) ===")
    nitto_edges = atp_graph.edges.filter(
        (F.col("tourn_name") == "nitto-atp-finals") &
        (F.col("tourn_start_year") == 2020)
    )

    # Conserver uniquement les 8 joueurs participant au tournoi
    nitto_player_ids = (
        nitto_edges.select(F.col("src").alias("id"))
        .union(nitto_edges.select(F.col("dst").alias("id")))
        .distinct()
    )
    nitto_vertices = atp_graph.vertices.join(nitto_player_ids, on="id", how="inner")
    nitto_graph = GraphFrame(nitto_vertices, nitto_edges)

    print(f"Participants Nitto ATP Finals 2020 ({nitto_graph.vertices.count()} joueurs) :")
    nitto_graph.vertices.select("id", "first_name", "last_name", "flag_code", "birthdate").show(truncate=False)

    # =========================================================================
    # 5. Détecter les deux groupes du tournoi et lister les joueurs (4 par groupe)
    # =========================================================================
    print("\n=== 5. Détection des deux groupes (4 joueurs par groupe) ===")
    # On isole les matchs de poule ('Round Robin') afin que les demi-finales et la finale
    # ne relient pas les deux groupes entre eux.
    rr_edges = nitto_graph.edges.filter(F.col("tourn_round") == "Round Robin")
    rr_graph = GraphFrame(nitto_graph.vertices, rr_edges)

    cc = rr_graph.connectedComponents()
    # Attribution d'un numéro de groupe lisible (Groupe 1, Groupe 2)
    group_map = (
        cc.select("component")
        .distinct()
        .orderBy("component")
        .withColumn("groupe", F.concat(F.lit("Groupe "), F.row_number().over(Window.orderBy("component"))))
    )

    players_with_groups = (
        cc.join(group_map, on="component")
        .select(
            "groupe",
            "id",
            F.concat_ws(" ", F.col("first_name"), F.col("last_name")).alias("joueur"),
            "flag_code"
        )
        .orderBy("groupe", "joueur")
    )
    players_with_groups.show(truncate=False)

    # =========================================================================
    # 6. Lister les deux joueurs qualifiés pour chaque groupe (basé sur les victoires)
    # =========================================================================
    print("\n=== 6. Deux joueurs qualifiés par groupe (selon les victoires en poule) ===")
    rr_wins = rr_graph.outDegrees.withColumnRenamed("outDegree", "victoires_poule")

    standings = (
        players_with_groups
        .join(rr_wins, on="id", how="left")
        .fillna({"victoires_poule": 0})
    )

    rank_window = Window.partitionBy("groupe").orderBy(F.col("victoires_poule").desc(), F.col("joueur").asc())
    qualified = (
        standings
        .withColumn("rang_groupe", F.row_number().over(rank_window))
        .filter(F.col("rang_groupe") <= 2)
        .select("groupe", "rang_groupe", "id", "joueur", "flag_code", "victoires_poule")
        .orderBy("groupe", "rang_groupe")
    )
    qualified.show(truncate=False)

    # =========================================================================
    # 7. Sous-graphe filtré sur Grand Slam, Masters 1000 et ATP 500
    # =========================================================================
    print("\n=== 7. Sous-graphe des tournois majeurs (Grand Slam, Masters 1000, ATP 500) ===")
    tournaments_df = (
        spark.read.option("header", True)
        .option("inferSchema", True)
        .csv(f"{data_dir}/tournaments_2020-2022.csv")
        .select(
            F.col("tourn_id"),
            F.col("tourn_start_year").cast("int").alias("tourn_start_year"),
            F.col("tourn_type")
        )
        .dropDuplicates(["tourn_id", "tourn_start_year"])
    )

    target_types = ["Grand Slam", "Masters 1000", "ATP 500"]

    major_edges = (
        atp_graph.edges
        .join(tournaments_df, on=["tourn_id", "tourn_start_year"], how="inner")
        .filter(F.col("tourn_type").isin(target_types))
    )

    major_graph = GraphFrame(atp_graph.vertices, major_edges)
    print(f"Nombre total de matchs (2020-2022) dans {target_types} : {major_graph.edges.count()}")
    major_graph.edges.groupBy("tourn_type").count().orderBy(F.col("count").desc()).show()

    # =========================================================================
    # 8. Top 10 des joueurs les mieux classés en 2020 sur ces 3 catégories
    #    (Deux alternatives)
    # =========================================================================
    print("\n=== 8. Top 10 joueurs en 2020 (Grand Slam, Masters 1000, ATP 500) ===")

    major_2020_edges = major_graph.edges.filter(F.col("tourn_start_year") == 2020)
    active_2020_ids = (
        major_2020_edges.select(F.col("src").alias("id"))
        .union(major_2020_edges.select(F.col("dst").alias("id")))
        .distinct()
    )
    major_2020_vertices = major_graph.vertices.join(active_2020_ids, on="id", how="inner")
    major_2020_graph = GraphFrame(major_2020_vertices, major_2020_edges)

    # --- Alternative 1 : Nombre de victoires (outDegrees) & points pondérés par catégorie ---
    print("\n--- Alternative 1 : Classement par victoires (outDegrees) et score pondéré ---")
    weighted_wins = (
        major_2020_graph.edges
        .withColumn(
            "poids_tournoi",
            F.when(F.col("tourn_type") == "Grand Slam", 2000)
            .when(F.col("tourn_type") == "Masters 1000", 1000)
            .when(F.col("tourn_type") == "ATP 500", 500)
            .otherwise(0)
        )
        .groupBy(F.col("src").alias("id"))
        .agg(
            F.count("*").alias("victoires_2020"),
            F.sum("poids_tournoi").alias("points_ponderes")
        )
    )

    top10_alt1 = (
        major_2020_graph.vertices
        .join(weighted_wins, on="id", how="inner")
        .select(
            "id",
            F.concat_ws(" ", F.col("first_name"), F.col("last_name")).alias("joueur"),
            "flag_code",
            "victoires_2020",
            "points_ponderes"
        )
        .orderBy(F.col("victoires_2020").desc(), F.col("points_ponderes").desc())
        .limit(10)
    )
    top10_alt1.show(truncate=False)

    # --- Alternative 2 : PageRank sur le graphe inversé (Loser -> Winner) ---
    # L'importance est transférée du perdant (src inversé) vers le vainqueur (dst inversé)
    print("\n--- Alternative 2 : Classement par importance structurelle (PageRank sur graphe inversé) ---")
    reversed_2020_edges = major_2020_graph.edges.select(
        F.col("dst").alias("src"),
        F.col("src").alias("dst"),
        "tourn_type",
        "tourn_name"
    )
    reversed_2020_graph = GraphFrame(major_2020_graph.vertices, reversed_2020_edges)

    pr_results = reversed_2020_graph.pageRank(resetProbability=0.15, maxIter=15)

    top10_alt2 = (
        pr_results.vertices
        .join(weighted_wins, on="id", how="left")
        .fillna({"victoires_2020": 0})
        .select(
            "id",
            F.concat_ws(" ", F.col("first_name"), F.col("last_name")).alias("joueur"),
            "flag_code",
            F.round(F.col("pagerank"), 4).alias("pagerank_score"),
            "victoires_2020"
        )
        .orderBy(F.col("pagerank_score").desc())
        .limit(10)
    )
    top10_alt2.show(truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()