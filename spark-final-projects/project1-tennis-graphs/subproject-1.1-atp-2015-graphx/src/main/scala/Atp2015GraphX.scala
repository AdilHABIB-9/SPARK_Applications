import org.apache.spark.sql.SparkSession
import org.apache.spark.graphx._
import org.apache.spark.rdd.RDD

case class Player(name: String, country: String)
case class Match(matchType: String, points: Int, head2HeadCount: Int)

object Atp2015GraphX {
  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("SubProject 1.1 - Final ATP Tour 2015 (GraphX)")
      .getOrCreate()

    val sc = spark.sparkContext
    sc.setLogLevel("ERROR")

    // =========================================================================
    // Construction des Sommets (Joueurs) et des Arêtes (Matchs : Gagnant -> Perdant)
    // =========================================================================
    val players: RDD[(VertexId, Player)] = sc.parallelize(Array(
      (1L,  Player("Novak Djokovic", "SRB")),
      (3L,  Player("Roger Federer",  "SUI")),
      (5L,  Player("Tomas Berdych",  "CZE")),
      (7L,  Player("Kei Nishikori",  "JPN")),
      (11L, Player("Andy Murray",    "GBR")),
      (15L, Player("Stan Wawrinka",  "SUI")),
      (17L, Player("Rafael Nadal",   "ESP")),
      (19L, Player("David Ferrer",   "ESP"))
    ))

    val matches: RDD[Edge[Match]] = sc.parallelize(Array(
      // Groupe 1 (G1)
      Edge(1L, 5L,  Match("G1", 1, 1)),
      Edge(1L, 7L,  Match("G1", 1, 1)),
      Edge(3L, 1L,  Match("G1", 1, 1)),
      Edge(3L, 5L,  Match("G1", 1, 1)),
      Edge(3L, 7L,  Match("G1", 1, 1)),
      Edge(7L, 5L,  Match("G1", 1, 1)),
      // Groupe 2 (G2)
      Edge(11L, 19L, Match("G2", 1, 1)),
      Edge(15L, 11L, Match("G2", 1, 1)),
      Edge(15L, 19L, Match("G2", 1, 1)),
      Edge(17L, 11L, Match("G2", 1, 1)),
      Edge(17L, 15L, Match("G2", 1, 1)),
      Edge(17L, 19L, Match("G2", 1, 1)),
      // Demi-finales (S)
      Edge(3L, 15L, Match("S", 5, 1)),
      Edge(1L, 17L, Match("S", 5, 1)),
      // Finale (F)
      Edge(1L, 3L,  Match("F", 11, 1))
    ))

    val graph: Graph[Player, Match] = Graph(players, matches).cache()

    // =========================================================================
    // 1. Lister tous les détails du match
    // =========================================================================
    println("\n=== 1. Tous les détails des matchs (Edges) ===")
    graph.edges.collect().foreach { e =>
      println(s"SrcID: ${e.srcId} -> DstID: ${e.dstId} | Type: ${e.attr.matchType}, Points: ${e.attr.points}, H2H: ${e.attr.head2HeadCount}")
    }

    // =========================================================================
    // 2. Lister tous les matchs sous la forme :
    //    nom_vainqueur a battu nom_perdant lors du match type_match.
    // =========================================================================
    println("\n=== 2. Résultats lisibles des matchs (Triplets) ===")
    graph.triplets.collect().foreach { t =>
      println(s"${t.srcAttr.name} a battu ${t.dstAttr.name} lors du match ${t.attr.matchType}.")
    }

    // =========================================================================
    // 3. Lister en ordre tous les vainqueurs du Groupe 1 avec le total des points
    // =========================================================================
    println("\n=== 3. Vainqueurs du Groupe 1 (classés par points) ===")
    val g1Points = graph.triplets
      .filter(_.attr.matchType == "G1")
      .map(t => (t.srcAttr.name, t.attr.points))
      .reduceByKey(_ + _)
      .sortBy(_._2, ascending = false)
    g1Points.collect().foreach { case (name, pts) => println(s"$name : $pts pts") }

    // =========================================================================
    // 4. Lister en ordre tous les vainqueurs du Groupe 2 avec le total des points
    // =========================================================================
    println("\n=== 4. Vainqueurs du Groupe 2 (classés par points) ===")
    val g2Points = graph.triplets
      .filter(_.attr.matchType == "G2")
      .map(t => (t.srcAttr.name, t.attr.points))
      .reduceByKey(_ + _)
      .sortBy(_._2, ascending = false)
    g2Points.collect().foreach { case (name, pts) => println(s"$name : $pts pts") }

    // =========================================================================
    // 5. Lister tous les vainqueurs des demi-finales avec les points du match
    // =========================================================================
    println("\n=== 5. Vainqueurs des demi-finales (S) ===")
    graph.triplets
      .filter(_.attr.matchType == "S")
      .collect()
      .foreach(t => println(s"${t.srcAttr.name} : ${t.attr.points} pts (contre ${t.dstAttr.name})"))

    // =========================================================================
    // 6. Afficher le vainqueur final avec les points du match
    // =========================================================================
    println("\n=== 6. Vainqueur de la finale (F) ===")
    graph.triplets
      .filter(_.attr.matchType == "F")
      .collect()
      .foreach(t => println(s"${t.srcAttr.name} : ${t.attr.points} pts (contre ${t.dstAttr.name})"))

    // =========================================================================
    // 7. Lister les joueurs avec le total de points gagnés pendant tout le tournoi
    // =========================================================================
    println("\n=== 7. Total des points gagnés par joueur sur tout le tournoi ===")
    val pointsById: VertexRDD[Int] = graph.aggregateMessages[Int](
      triplet => triplet.sendToSrc(triplet.attr.points),
      _ + _
    )
    val totalPointsPlayers = graph.vertices
      .leftOuterJoin(pointsById)
      .map { case (id, (player, ptsOpt)) => (id, player, ptsOpt.getOrElse(0)) }
      .sortBy(_._3, ascending = false)

    totalPointsPlayers.collect().foreach { case (_, player, pts) =>
      println(s"${player.name} (${player.country}) : $pts pts")
    }

    // =========================================================================
    // 8. Trouver le vainqueur du tournoi (plus grand nombre de points gagnés)
    // =========================================================================
    println("\n=== 8. Vainqueur du tournoi (maximum de points) ===")
    val (_, champion, maxPts) = totalPointsPlayers.first()
    println(s"Champion : ${champion.name} (${champion.country}) avec $maxPts points")

    // =========================================================================
    // 9. Joueurs qui se sont affrontés plus d'une fois dans le tournoi
    // =========================================================================
    println("\n=== 9. Confrontations multiples (> 1 match) ===")
    val playerMap = graph.vertices.collectAsMap()
    val rematches = graph.edges
      .map { e =>
        val pair = if (e.srcId < e.dstId) (e.srcId, e.dstId) else (e.dstId, e.srcId)
        (pair, e.attr.head2HeadCount)
      }
      .reduceByKey(_ + _)
      .filter(_._2 > 1)

    rematches.collect().foreach { case ((idA, idB), count) =>
      println(s"${playerMap(idA).name} et ${playerMap(idB).name} ont joué $count fois.")
    }

    // =========================================================================
    // 10. Joueurs avec >= 1 victoire, >= 1 défaite, et les deux
    // =========================================================================
    println("\n=== 10. Statistiques Victoires / Défaites ===")
    val degrees = graph.vertices
      .leftOuterJoin(graph.outDegrees)
      .leftOuterJoin(graph.inDegrees)
      .map { case (id, ((player, winsOpt), lossesOpt)) =>
        (id, player, winsOpt.getOrElse(0), lossesOpt.getOrElse(0))
      }
      .cache()

    println("-- Joueurs avec au moins 1 victoire :")
    degrees.filter(_._3 >= 1).collect().foreach { case (_, p, w, _) => println(s"  ${p.name} ($w victoires)") }

    println("-- Joueurs avec au moins 1 défaite :")
    degrees.filter(_._4 >= 1).collect().foreach { case (_, p, _, l) => println(s"  ${p.name} ($l défaites)") }

    println("-- Joueurs avec au moins 1 victoire ET au moins 1 défaite :")
    degrees.filter { case (_, _, w, l) => w >= 1 && l >= 1 }.collect().foreach { case (_, p, w, l) =>
      println(s"  ${p.name} ($w victoires, $l défaites)")
    }

    // =========================================================================
    // 11. Joueurs qui n'ont aucune victoire
    // =========================================================================
    println("\n=== 11. Joueurs sans aucune victoire ===")
    degrees.filter(_._3 == 0).collect().foreach { case (_, p, _, _) => println(s"  ${p.name}") }

    // =========================================================================
    // 12. Joueurs qui n'ont subi aucune perte
    // =========================================================================
    println("\n=== 12. Joueurs invaincus (aucune défaite) ===")
    degrees.filter(_._4 == 0).collect().foreach { case (_, p, _, _) => println(s"  ${p.name}") }

    // =========================================================================
    // 13. Top 3 joueurs les plus importants selon PageRank (graphe inversé)
    // =========================================================================
    println("\n=== 13. Top 3 joueurs les plus importants (PageRank sur graphe inversé) ===")
    // Inversion du graphe : l'arête pointe désormais du perdant vers le vainqueur
    val reversedGraph = graph.reverse
    val ranks = reversedGraph.pageRank(0.0001).vertices

    val top3PageRank = graph.vertices
      .join(ranks)
      .join(degrees.map { case (id, _, w, l) => (id, (w, l)) })
      .map { case (_, ((player, rank), (wins, losses))) => (player, rank, wins, losses) }
      .sortBy(_._2, ascending = false)
      .take(3)

    top3PageRank.zipWithIndex.foreach { case ((player, rank, wins, losses), idx) =>
      println(f"  #${idx + 1} ${player.name} (${player.country}) | PageRank = $rank%.4f | Victoires = $wins, Défaites = $losses")
    }

    spark.stop()
  }
}