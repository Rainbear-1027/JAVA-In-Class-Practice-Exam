import java.awt.Color;
import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import javax.imageio.ImageIO;

public class edgesignals {
    public static void main(String[] args) {
        String inputPath;
        String outputPrefix;

        if (args.length < 1) {
            inputPath = "C:\\Users\\User\\Desktop\\新增資料夾 (2)\\southeast.jpg";
            outputPrefix = "southeast_multithreshold";
            System.out.println("No input image provided. Using default: " + inputPath);
        } else {
            inputPath = args[0];
            outputPrefix = args.length >= 2 ? args[1] : "multithreshold";
        }

        try {
            BufferedImage input = ImageIO.read(new File(inputPath));
            if (input == null) {
                System.err.println("Cannot read image: " + inputPath);
                return;
            }

            double[][] gray = toGrayscale(input);
            int[] histogram = computeHistogram(gray);
            int[] thresholds = findOptimalThresholds(histogram);
            int t1 = thresholds[0];
            int t2 = thresholds[1];

            BufferedImage segmented = createSegmentedImage(gray, t1, t2);
            BufferedImage objectMask = createObjectMask(gray, t2);
            int[][] labels = labelComponents(objectMask);
            int targetLabel = findCentralComponent(labels);
            BufferedImage greenOverlay = createGreenOverlay(input, labels, targetLabel);

            saveImage(segmented, outputPrefix + "_segmented.png");
            saveImage(objectMask, outputPrefix + "_object_mask.png");
            saveImage(greenOverlay, outputPrefix + "_middle_green.png");

            System.out.println("Multi-threshold segmentation completed.");
            System.out.println("Threshold values: t1=" + t1 + ", t2=" + t2);
            System.out.println("Saved:");
            System.out.println("  " + outputPrefix + "_segmented.png");
            System.out.println("  " + outputPrefix + "_object_mask.png");
            System.out.println("  " + outputPrefix + "_middle_green.png");
        } catch (IOException e) {
            System.err.println("Error processing image: " + e.getMessage());
        }
    }

    private static double[][] toGrayscale(BufferedImage image) {
        int width = image.getWidth();
        int height = image.getHeight();
        double[][] gray = new double[height][width];

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int rgb = image.getRGB(x, y);
                Color c = new Color(rgb);
                double value = 0.299 * c.getRed() + 0.587 * c.getGreen() + 0.114 * c.getBlue();
                gray[y][x] = value;
            }
        }

        return gray;
    }

    private static int[] computeHistogram(double[][] gray) {
        int[] histogram = new int[256];
        for (int y = 0; y < gray.length; y++) {
            for (int x = 0; x < gray[0].length; x++) {
                int value = clamp((int) Math.round(gray[y][x]), 0, 255);
                histogram[value]++;
            }
        }
        return histogram;
    }

    private static int[] findOptimalThresholds(int[] histogram) {
        int total = 0;
        double sumAll = 0;
        for (int i = 0; i < histogram.length; i++) {
            total += histogram[i];
            sumAll += i * histogram[i];
        }

        double bestVariance = -1;
        int bestT1 = 0;
        int bestT2 = 0;

        int[] cumulativeCount = new int[256];
        double[] cumulativeSum = new double[256];
        cumulativeCount[0] = histogram[0];
        cumulativeSum[0] = 0.0;
        for (int i = 1; i < 256; i++) {
            cumulativeCount[i] = cumulativeCount[i - 1] + histogram[i];
            cumulativeSum[i] = cumulativeSum[i - 1] + i * histogram[i];
        }

        for (int t1 = 0; t1 < 255; t1++) {
            int w0 = cumulativeCount[t1];
            double mu0 = w0 > 0 ? cumulativeSum[t1] / w0 : 0;

            for (int t2 = t1 + 1; t2 < 256; t2++) {
                int w1 = cumulativeCount[t2] - cumulativeCount[t1];
                double mu1 = w1 > 0 ? (cumulativeSum[t2] - cumulativeSum[t1]) / w1 : 0;

                int w2 = total - cumulativeCount[t2];
                double mu2 = w2 > 0 ? (sumAll - cumulativeSum[t2]) / w2 : 0;

                double w0Norm = (double) w0 / total;
                double w1Norm = (double) w1 / total;
                double w2Norm = (double) w2 / total;
                double muTotal = sumAll / total;
                double variance = w0Norm * Math.pow(mu0 - muTotal, 2)
                        + w1Norm * Math.pow(mu1 - muTotal, 2)
                        + w2Norm * Math.pow(mu2 - muTotal, 2);

                if (variance > bestVariance) {
                    bestVariance = variance;
                    bestT1 = t1;
                    bestT2 = t2;
                }
            }
        }

        return new int[]{bestT1, bestT2};
    }

    private static BufferedImage createSegmentedImage(double[][] gray, int t1, int t2) {
        int height = gray.length;
        int width = gray[0].length;
        BufferedImage output = new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY);

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int value = clamp((int) Math.round(gray[y][x]), 0, 255);
                int classValue;
                if (value < t1) {
                    classValue = 0;
                } else if (value < t2) {
                    classValue = 128;
                } else {
                    classValue = 255;
                }
                int rgb = new Color(classValue, classValue, classValue).getRGB();
                output.setRGB(x, y, rgb);
            }
        }

        return output;
    }

    private static BufferedImage createObjectMask(double[][] gray, int threshold) {
        int height = gray.length;
        int width = gray[0].length;
        BufferedImage output = new BufferedImage(width, height, BufferedImage.TYPE_BYTE_GRAY);

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int value = clamp((int) Math.round(gray[y][x]), 0, 255);
                int maskValue = value < threshold ? 255 : 0;
                int rgb = new Color(maskValue, maskValue, maskValue).getRGB();
                output.setRGB(x, y, rgb);
            }
        }

        return output;
    }

    private static int[][] labelComponents(BufferedImage mask) {
        int width = mask.getWidth();
        int height = mask.getHeight();
        int[][] labels = new int[height][width];
        int currentLabel = 0;

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                if (labels[y][x] == 0 && isObjectPixel(mask, x, y)) {
                    currentLabel++;
                    floodFill(mask, labels, x, y, currentLabel);
                }
            }
        }

        return labels;
    }

    private static void floodFill(BufferedImage mask, int[][] labels, int startX, int startY, int label) {
        int width = mask.getWidth();
        int height = mask.getHeight();
        java.util.ArrayDeque<int[]> queue = new java.util.ArrayDeque<>();
        queue.add(new int[]{startX, startY});
        labels[startY][startX] = label;

        while (!queue.isEmpty()) {
            int[] point = queue.removeFirst();
            int x = point[0];
            int y = point[1];

            int[][] directions = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
            for (int[] d : directions) {
                int nx = x + d[0];
                int ny = y + d[1];
                if (nx >= 0 && nx < width && ny >= 0 && ny < height
                        && labels[ny][nx] == 0 && isObjectPixel(mask, nx, ny)) {
                    labels[ny][nx] = label;
                    queue.add(new int[]{nx, ny});
                }
            }
        }
    }

    private static boolean isObjectPixel(BufferedImage mask, int x, int y) {
        int rgb = mask.getRGB(x, y);
        int gray = new Color(rgb).getRed();
        return gray > 128;
    }

    private static int findCentralComponent(int[][] labels) {
        int height = labels.length;
        int width = labels[0].length;
        int centerX = width / 2;
        int centerY = height / 2;

        java.util.Map<Integer, int[]> stats = new java.util.HashMap<>();
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int label = labels[y][x];
                if (label > 0) {
                    stats.computeIfAbsent(label, k -> new int[3]);
                    int[] data = stats.get(label);
                    data[0] += x;
                    data[1] += y;
                    data[2] += 1;
                }
            }
        }

        double bestDistance = Double.MAX_VALUE;
        int bestLabel = 0;
        for (java.util.Map.Entry<Integer, int[]> entry : stats.entrySet()) {
            int label = entry.getKey();
            int[] data = entry.getValue();
            double avgX = (double) data[0] / data[2];
            double avgY = (double) data[1] / data[2];
            double distance = Math.hypot(avgX - centerX, avgY - centerY);
            if (distance < bestDistance) {
                bestDistance = distance;
                bestLabel = label;
            }
        }

        return bestLabel;
    }

    private static BufferedImage createGreenOverlay(BufferedImage original, int[][] labels, int targetLabel) {
        int width = original.getWidth();
        int height = original.getHeight();
        BufferedImage output = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                if (labels[y][x] == targetLabel && targetLabel > 0) {
                    Color originalColor = new Color(original.getRGB(x, y));
                    int red = originalColor.getRed() / 4;
                    int green = 255;
                    int blue = originalColor.getBlue() / 4;
                    output.setRGB(x, y, new Color(red, green, blue).getRGB());
                } else {
                    output.setRGB(x, y, original.getRGB(x, y));
                }
            }
        }

        return output;
    }

    private static void saveImage(BufferedImage image, String path) throws IOException {
        File outFile = new File(path);
        ImageIO.write(image, "png", outFile);
    }

    private static int clamp(int value, int min, int max) {
        return value < min ? min : (value > max ? max : value);
    }
}

