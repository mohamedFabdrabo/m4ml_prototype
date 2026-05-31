package org.uni.potsdam.process;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.List;

public class PythonPartitioner {

  public static void runPartitioning(
      String venvPath, 
      String scriptPath, 
      String npzPath, 
      String destPath, 
      int partitions, 
      double alphaTrain, 
      double alphaTest) throws Exception {

    List<String> command = new ArrayList<>();
    command.add(venvPath);
    command.add(scriptPath);
    command.add("--file_path");    command.add(npzPath);
    command.add("--dest_path");    command.add(destPath);
    command.add("--partitions");   command.add(String.valueOf(partitions));
    command.add("--alpha_train");  command.add(String.valueOf(alphaTrain));
    command.add("--alpha_test");   command.add(String.valueOf(alphaTest));

    ProcessBuilder pb = new ProcessBuilder(command);
    pb.redirectErrorStream(true);

    System.out.println("🚀 Starting Python Partitioning...");
    Process process = pb.start();

    try (BufferedReader reader = new BufferedReader(new InputStreamReader(process.getInputStream()))) {
      String line;
      while ((line = reader.readLine()) != null) {
          System.out.println("[PYTHON] " + line);
      }
    }

    int exitCode = process.waitFor();
    if (exitCode != 0) {
      throw new RuntimeException("Python partitioning failed with exit code: " + exitCode);
    }
    System.out.println("✅ Partitioning successful.");
  }
}
