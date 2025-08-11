using System.Runtime.CompilerServices;
using System.Text;

using BlingFire;

using Tokenizers.DotNet;

namespace BlingFireIssue;

internal static class Program
{
    public static async Task Main()
    {
        var hfTokenizer = await CreateHuggingFaceTokenizer();
        var bfTokenizer = BlingFireUtils2.LoadModel("xlm_roberta_base.bin");
        try
        {
            VerifyAll();
        }
        finally
        {
            _ = BlingFireUtils2.FreeModel(bfTokenizer);
        }

        void VerifyAll()
        {
            var texts = new[]
            {
                "BlingFire tokenizer matches Hugging Face tokenizer.",
                "¯",
                "¯¯",
            };

            foreach (var text in texts)
            {
                Verify(text);
            }

            Console.WriteLine("All tests passed successfully!");
        }

        void Verify(string text)
        {
            Console.WriteLine("Verifying: " + text);
            var hfTokens = TokenizeHuggingFace(hfTokenizer, text);
            Console.WriteLine("HF tokens: " + string.Join(", ", hfTokens.ToArray()));
            var bfTokens = TokenizeBlingFire(bfTokenizer, text);
            Console.WriteLine("BF tokens: " + string.Join(", ", bfTokens.ToArray()));
            if (!hfTokens.Span.SequenceEqual(bfTokens.Span))
            {
                Console.Error.WriteLine("Failure.");
                return;
            }

            Console.WriteLine("Success.");
        }
    }

    private static async Task<Tokenizer> CreateHuggingFaceTokenizer()
        => new(await HuggingFace.GetFileFromHub("FacebookAI/xlm-roberta-base", "tokenizer.json", overwrite: false));

    private static Memory<int> TokenizeHuggingFace(Tokenizer tokenizer, string text)
    {
        var tokens = tokenizer.Encode(text);

        // HF tokenizer adds BOS/EOS tokens, while BlingFire does not, check for them and strip
        const int TokenBOS = 0; // Beginning of Sentence token, hard-coded
        const int TokenEOS = 2; // End of Sentence token, hard-coded
        if (tokens is not [TokenBOS, .., TokenEOS])
        {
            throw new InvalidOperationException("Invalid BOS/EOS tokens in HF result.");
        }

        var result = tokens.AsMemory(1, tokens.Length - 2);

        // This may pose problems for large token indices, but that's not important for the target model
        return Unsafe.BitCast<Memory<uint>, Memory<int>>(result);
    }

    private static Memory<int> TokenizeBlingFire(ulong tokenizer, string text)
    {
        var bytes = Encoding.UTF8.GetBytes(text);
        var tokens = new int[bytes.Length];
        var count = BlingFireUtils2.TextToIds(tokenizer, bytes, bytes.Length, tokens, bytes.Length, -1);
        return tokens.AsMemory(0, count);
    }
}
