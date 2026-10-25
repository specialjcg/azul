module LoginTest exposing (suite)

import Api
import Decoders
import Encoders
import Expect
import Json.Decode as Decode
import Json.Encode as Encode
import Login exposing (Mode(..), Outcome(..))
import Test exposing (Test, describe, test)


refused : String -> String
refused error =
    Encode.encode 0 (Encode.object [ ( "error", Encode.string error ) ])


filled : Login.Model
filled =
    Login.init
        |> Login.update (Login.SetEmail "ann@example.com")
        |> stillOpen
        |> Login.update (Login.SetPassword "Secret12")
        |> stillOpen


stillOpen : ( Outcome, Cmd Login.Msg ) -> Login.Model
stillOpen ( outcome, _ ) =
    case outcome of
        Open model ->
            model

        _ ->
            Login.init


isOpen : Outcome -> Bool
isOpen outcome =
    case outcome of
        Open _ ->
            True

        _ ->
            False


suite : Test
suite =
    describe "Login"
        [ test "a login sends the e-mail and the password" <|
            \_ ->
                Encode.encode 0 (Encoders.credentials { email = "ann@example.com", password = "Secret12" })
                    |> Expect.equal """{"email":"ann@example.com","password":"Secret12"}"""
        , test "a sign-up also sends the name shown to the others" <|
            \_ ->
                Encode.encode 0 (Encoders.registration { email = "ann@example.com", username = "ann", password = "Secret12" })
                    |> Expect.equal """{"email":"ann@example.com","username":"ann","password":"Secret12"}"""
        , test "the answer names the account" <|
            \_ ->
                Decode.decodeString Decoders.authAnswer """{"token":"t","user":{"id":"1","username":"ann"}}"""
                    |> Expect.equal (Ok "ann")
        , test "wrong credentials are told without saying which one" <|
            \_ ->
                Api.refusal 401 (refused "Invalid credentials")
                    |> Expect.equal "E-mail ou mot de passe incorrect."
        , test "an e-mail already registered is told" <|
            \_ ->
                Api.refusal 409 (refused "Email already registered")
                    |> Expect.equal "Cet e-mail a déjà un compte : connecte-toi."
        , test "a weak password gives the rules" <|
            \_ ->
                Api.refusal 400 (refused "Password must contain at least one digit")
                    |> Expect.equal Api.passwordRules
        , test "a name too short or too long gives its length" <|
            \_ ->
                Api.refusal 400 (refused "Username must be 3-30 characters")
                    |> Expect.equal "Le pseudo doit faire de 3 à 30 caractères."
        , test "too many attempts ask to wait" <|
            \_ ->
                Api.refusal 429 ""
                    |> Expect.equal "Trop d'essais : réessaie dans une minute."
        , test "other refusals keep their status" <|
            \_ ->
                Api.refusal 500 (refused "Database error")
                    |> Expect.equal "Connexion impossible (500) : réessaie plus tard."
        , test "a login accepted closes the form on the account" <|
            \_ ->
                Login.update (Login.Answered (Ok "ann")) filled
                    |> Tuple.first
                    |> Expect.equal (LoggedIn "ann")
        , test "a login refused keeps the form open with the reason" <|
            \_ ->
                Login.update (Login.Answered (Err "E-mail ou mot de passe incorrect.")) filled
                    |> stillOpen
                    |> .refusal
                    |> Expect.equal (Just "E-mail ou mot de passe incorrect.")
        , test "a sign-up without a name is not sent" <|
            \_ ->
                Login.update (Login.Choose SignUp) filled
                    |> stillOpen
                    |> Login.update Login.Submit
                    |> stillOpen
                    |> .sending
                    |> Expect.equal False
        , test "a complete login is sent" <|
            \_ ->
                Login.update Login.Submit filled
                    |> stillOpen
                    |> .sending
                    |> Expect.equal True
        , test "cancelling closes the form" <|
            \_ ->
                Login.update Login.Cancel filled
                    |> Tuple.first
                    |> isOpen
                    |> Expect.equal False
        ]
