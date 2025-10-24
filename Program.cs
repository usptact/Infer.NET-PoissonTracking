using System;
using Microsoft.ML.Probabilistic.Models;
using Microsoft.ML.Probabilistic.Distributions;
using Range = Microsoft.ML.Probabilistic.Models.Range;

namespace PoissonTracking
{
    public class Program
    {
        /// <summary>
        /// Generates synthetic data from the model:
        /// p(x_1) ~ Normal(0, 100)
        /// p(x_t | x_{t-1}) ~ Normal(x_{t-1}, 0.01)
        /// p(y_t | x_t) ~ Poisson(exp(x_t))
        /// 
        /// Neat trick in machine learning how to couple different types of variables together + get efficient inference!
        /// 
        /// </summary>
        static (double[] trueX, int[] observations) GenerateData(int timeSteps, Random rng)
        {
            var trueX = new double[timeSteps];
            var observations = new int[timeSteps];

            // Initial state x_1 ~ N(0, 100)
            trueX[0] = GaussianSample(rng);

            // Generate remaining states as random walk
            for (int t = 1; t < timeSteps; t++)
            {
                trueX[t] = trueX[t - 1] + Math.Sqrt(0.1) * GaussianSample(rng);
            }

            // Generate Poisson observations with rate = exp(x_t)
            for (int t = 0; t < timeSteps; t++)
            {
                double rate = Math.Exp(trueX[t]);
                observations[t] = PoissonSample(rate, rng);
            }

            return (trueX, observations);
        }

        /// <summary>
        /// Sample from standard normal using Box-Muller transform
        /// </summary>
        static double GaussianSample(Random rng)
        {
            double u1 = rng.NextDouble();
            double u2 = rng.NextDouble();
            return Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2);
        }

        /// <summary>
        /// Sample from Poisson using inverse transform
        /// </summary>
        static int PoissonSample(double lambda, Random rng)
        {
            double L = Math.Exp(-lambda);
            double p = 1.0;
            int k = 0;
            do
            {
                k++;
                p *= rng.NextDouble();
            } while (p > L);
            return k - 1;
        }

        public static void Main(string[] args)
        {
            int timeSteps = 100;
            var rng = new Random(12345);

            // Generate synthetic data
            var (trueX, observations) = GenerateData(timeSteps, rng);

            // Build inference model
            var timeRange = new Range(timeSteps);

            // Latent states x_t (log-rates)
            var x = Variable.Array<double>(timeRange).Named("x");

            // Observed counts y_t
            var y = Variable.Array<int>(timeRange).Named("y");

            // Use Infer.NET ForEach to express initial vs transition dynamics and emissions
            using (var block = Variable.ForEach(timeRange))
            {
                var t = block.Index;

                // previous state expression (valid when t > 0)
                var prev = x[t - 1];

                using (Variable.If((t == 0).Named("Initial")))
                {
                    x[t] = Variable.GaussianFromMeanAndVariance(0.0, 100.0);
                }

                using (Variable.If((t > 0).Named("Transition")))
                {
                    x[t] = Variable.GaussianFromMeanAndVariance(prev, 0.1);
                }

                // emission: y_t ~ Poisson(exp(x_t))
                var logRate = x[t];
                var rate = Variable.Exp(logRate);
                y[t] = Variable.Poisson(rate);
            }

            // Set observations
            y.ObservedValue = observations;

            // Run inference
            var engine = new InferenceEngine();
            engine.NumberOfIterations = 1000;
            var xPosterior = engine.Infer<Gaussian[]>(x);

            // Compare true vs inferred rates and print posterior stats for x
            // Use fixed-width columns for aligned output
            Console.WriteLine("{0,4} {1,12} {2,12} {3,6} {4,9} {5,9} {6,14} {7,14}", "Time", "TrueRate", "EstRate", "Obs", "mu(x)", "var(x)", "95%CI_low", "95%CI_high");
            Console.WriteLine(new string('-', 88));
            for (int t = 0; t < timeSteps; t++)
            {
                double trueRate = Math.Exp(trueX[t]);
                // posterior for x_t
                double mu = xPosterior[t].GetMean();
                double variance = xPosterior[t].GetVariance();
                double sd = Math.Sqrt(Math.Max(0.0, variance));
                double ciLow = mu - 1.96 * sd;
                double ciHigh = mu + 1.96 * sd;
                // E[exp(x)] for x ~ N(mu, sigma^2) is exp(mu + sigma^2/2)
                double estRate = Math.Exp(mu + variance / 2);
                Console.WriteLine("{0,4} {1,12:F3} {2,12:F3} {3,6} {4,9:F3} {5,9:F3} {6,14:F3} {7,14:F3}",
                    t, trueRate, estRate, observations[t], mu, variance, ciLow, ciHigh);
            }
        }
    }
}
