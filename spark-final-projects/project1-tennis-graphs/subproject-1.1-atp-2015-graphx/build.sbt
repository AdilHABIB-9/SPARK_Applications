ThisBuild / version := "1.0"
ThisBuild / scalaVersion := "2.12.18"

val sparkVersion = "3.5.5"

lazy val root = (project in file("."))
  .settings(
    name := "atp-2015-graphx",
    libraryDependencies ++= Seq(
      "org.apache.spark" %% "spark-core"   % sparkVersion % "provided",
      "org.apache.spark" %% "spark-sql"    % sparkVersion % "provided",
      "org.apache.spark" %% "spark-graphx" % sparkVersion % "provided"
    ),
    scalacOptions ++= Seq(
      "-deprecation",
      "-feature",
      "-unchecked"
    )
  )