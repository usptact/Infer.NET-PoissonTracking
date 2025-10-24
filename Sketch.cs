using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Microsoft.ML.Probabilistic.Models;
using Microsoft.ML.Probabilistic.Distributions;
using Range = Microsoft.ML.Probabilistic.Models.Range;

namespace PoissonTracking
{
    public class Sketch
    {
        static void Main(string[] args)
        {
            // number of steps
            int T = 100;

            // create ranges
            Range time = new Range(T);

            // latent variable sequence
            VariableArray<double> x = Variable.Array<double>(time);

            // observed sequence of counts
            VariableArray<int> y = Variable.Array<int>(time);

            // first latent step
            x[time.First] = Variable.GaussianFromMeanAndVariance(0, 100);

            // transitional model: x_t | x_{t-1} ~ N(x_{t-1}, 0.01)
            using (Variable.ForEach(time))
            {
                using (Variable.If(time.Index > 0))
                {
                    x[time] = Variable.GaussianFromMeanAndVariance(x[time - 1], 0.01);
                }
            }
            
            // observatio model: y_t | x_t ~ Poisson(exp(x_t))
            using (Variable.ForEach(time))
            {
                Variable<double> lambda = Variable.Exp(x[time]);
                y[time] = Variable.Poisson(lambda);
            }
            
            y.ObservedValue = observedCounts;
            
            InferenceEngine inferenceEngine = new InferenceEngine();
            
            Gaussian[] posterior = inferenceEngine.Infer<Gaussian[]>(x);

        }
    }
}
